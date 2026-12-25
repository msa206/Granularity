// Host-side checkpoint I/O for the standalone viewer. The scene builder
// recreates immutable geometry, constraints and the Reset snapshot. Only
// current dynamics cross the file boundary. No CUDA launch path depends on it.
namespace {
template<class T>
void downloadRange(const Buf<T>& buffer, T* dst, size_t at, size_t count) {
    StateIO::require(at+count<=buffer.n);
    if (buffer.host) memcpy(dst,buffer.host+at,count*sizeof(T));
    else CK(cudaMemcpy(dst,buffer.p+at,count*sizeof(T),cudaMemcpyDeviceToHost));
}

template<class T>
void transferRange(StateIO& io, Buf<T>& buffer, std::vector<T>& values, size_t at) {
    const size_t count=values.size();
    if (!io.reading) downloadRange(buffer,values.data(),at,count);
    io.bytes(values.data(),count*sizeof(T));
}

// Save occupied neighbors and only their initialized friction and rolling history.
// Unoccupied GPU slots contain scratch data and must never be written.
void contactRows(StateIO& io, uint32_t total, uint32_t cap, uint32_t base, uint32_t count,
                 Buf<uint32_t>& used, Buf<uint32_t>& known, Buf<uint32_t>& list, Buf<uint32_t>& hist,
                 Buf<uint32_t>& roll, const std::vector<bool>& spins) {
    std::vector<uint32_t> slots(count), touching(count), indices(count), slips(count), rolls(count), packed(count*3);
    transferRange(io,used,slots,base);
    transferRange(io,known,touching,base);
    uint32_t mask=0;
    for (uint32_t i=0;i<count;++i) {
        StateIO::require(!(slots[i]&~kAllSlots) && !(touching[i]&~slots[i]));
        mask|=slots[i];
    }
    for (unsigned row=0;mask;++row,mask>>=1) {
        if (!(mask&1)) continue;
        const size_t at=size_t(row)*cap+base;
        if (!io.reading) {
            downloadRange(list,indices.data(),at,count);
            downloadRange(hist,slips.data(),at,count);
            if (roll.p) downloadRange(roll,rolls.data(),at,count);
        }
        const uint32_t bit=1u<<row;
        size_t size=0;
        for (uint32_t i=0;i<count;++i) if (slots[i]&bit) {
            packed[size++]=indices[i];
            if (!(touching[i]&bit)) continue;
            packed[size++]=slips[i];
            // Pairs inside a solid never had one
            packed[size++]=spins[base+i] || spins[indices[i]] ? rolls[i] : 0;
        }
        io.bytes(packed.data(),size*sizeof(uint32_t));
        if (io.reading) {
            size=0;
            for (uint32_t i=0;i<count;++i) if (slots[i]&bit) {
                indices[i]=packed[size++];
                StateIO::require(indices[i]<total && indices[i]!=base+i);
                if (touching[i]&bit) { slips[i]=packed[size++]; rolls[i]=packed[size++]; }
            }
            list.upload(indices.data(),count,at);
            hist.upload(slips.data(),count,at);
            if (roll.p) roll.upload(rolls.data(),count,at);
        }
    }
    if (io.reading) {
        used.upload(slots.data(),count,base);
        known.upload(touching.data(),count,base);
    }
}
}

// Projects from 0.2.2 have no numbers for the grains of solids and cloth. Links keep the order of the scene, so
// they tell which grain is which. All others look the same, and get the numbers that are left.
static std::vector<uint2> numbersFrom(const std::vector<uint32_t>& known) {
    std::vector<bool> taken(known.size());
    for (uint32_t number:known) if (number) {
        StateIO::require(number<=known.size() && !taken[number-1]);
        taken[number-1]=true;
    }
    std::vector<uint2> ids(known.size());
    uint32_t next=0;
    for (size_t i=0;i<ids.size();++i) {
        if (!known[i]) while (taken[next++]);
        ids[i]=make_uint2(known[i] ? known[i] : next,1);
    }
    return ids;
}

void Sim::checkpoint(StateIO& io) {
    auto& m=*d;
    // Snow, slime and foam remember more about each grain or link than this saves
    if (m.initialSize.p || m.linkMemory.p || m.events.p || m.impulses.p)
        throw std::runtime_error("Only standalone simulations can be saved as projects.");
    m.slice.settle(m.stream);
    m.flushRows();
    finish();
    // Keep the original scene intact for Reset, including any unbroken bonds.
    io.expect(uint32_t(m.initialPos.n));
    io.expect(m.nLinks);
    io.expect(uint32_t(m.wall.n));
    bool numbered=m.numbered;
    io.field(numbered);
    const bool find=m.numbered && !numbered && m.links.n;
    if (!find) StateIO::same(numbered,m.numbered);
    io.expect(m.rMax);
    uint32_t count=m.n;
    io.range(count,uint32_t(m.initialPos.n),m.cap);
    io.field(m.substepCount);
    io.field(m.sortedAt);
    io.field(m.unsorted);
    io.range(m.listed,0u,count);
    io.range(m.listAge,0,256);
    io.field(m.wakeAll);
    bool resting=m.idle;
    io.field(resting);
    // Preserve the settings comparison that wakes a settled pile on an edit.
    uint32_t settings=uint32_t(m.lastSettings.size());
    io.range(settings,0u,4096u);
    if (io.reading) m.lastSettings.resize(settings);
    io.bytes(m.lastSettings.data(),settings);
    io.range(m.lastDt,1e-6f,.01f);
    io.range(m.lastGdt2,-.01f,.01f);
    io.range(m.knownMaxY,-1001.f,1001.f);
    io.range(m.last.meanSpeed,0.f,1e6f);
    io.range(m.last.maxSpeed,0.f,1e6f);
    io.range(m.last.stickyLinks,0u,count*(kMaxNear/2));
    constexpr uint32_t chunk=131072;
    uint32_t awake=0,broken=0;
    std::vector<bool> spins(count,true);
    if (io.reading) {
        m.anySpin=false;
        m.last.minX=m.last.maxX=m.last.minZ=m.last.maxZ=0;
    } else for (uint32_t base=0;base<count;base+=chunk) {
        std::vector<float4> pos(std::min(chunk,count-base));
        downloadRange(m.pos[m.cur],pos.data(),base,pos.size());
        for (size_t i=0;i<pos.size();++i) {
            uint32_t w;
            memcpy(&w,&pos[i].w,sizeof w);
            spins[base+i]=!(w&kNoSpin);
        }
    }
    for (uint32_t base=0;base<count;base+=chunk) {
        const uint32_t n=std::min(chunk,count-base);
        std::vector<float4> pos(n);
        std::vector<uint64_t> move(n),spin(n);
        std::vector<uint32_t> phase(n);
        std::vector<uint8_t> calm(n);
        std::vector<float> pressure(n);
        std::vector<uint2> ids(numbered?n:0);
        transferRange(io,m.pos[m.cur],pos,base);
        transferRange(io,m.move[m.cur],move,base);
        if (!io.reading && m.spin[0].p) downloadRange(m.spin[m.cur],spin.data(),base,n);
        for (uint32_t i=0;i<n;++i) {
            uint32_t w;
            memcpy(&w,&pos[i].w,sizeof w);
            if (w&kSpinless) spin[i]=0;
        }
        io.bytes(spin.data(),n*sizeof(uint64_t));
        transferRange(io,m.phase,phase,base);
        transferRange(io,m.calm,calm,base);
        transferRange(io,m.pressure,pressure,base);
        if (numbered) transferRange(io,m.identity,ids,base);
        if (io.reading) {
            for (uint32_t i=0;i<n;++i) {
                auto& p=pos[i];
                uint32_t w;
                memcpy(&w,&p.w,sizeof w);
                StateIO::require(std::abs(p.x)<=1001 && std::abs(p.y)<=1001 && std::abs(p.z)<=1001 &&
                                 (w&255) && materialOf(w)==(phase[i]&255) && std::isfinite(pressure[i]));
                if (numbered) StateIO::require(ids[i].x && ids[i].x<=count);
                w&=~kGrabbed;  // a mouse drag ends when the project is closed
                if (materialOf(w)) m.sandOnly=false;
                m.last.minX=std::min(m.last.minX,p.x);
                m.last.maxX=std::max(m.last.maxX,p.x);
                m.last.minZ=std::min(m.last.minZ,p.z);
                m.last.maxZ=std::max(m.last.maxZ,p.z);
                if (!(w&kNoSpin)) {
                    // Sand poured on a wall, saved where there was room for its spin
                    m.allowSpin();
                    if (m.spin[0].p) m.anySpin=true; else w|=kNoSpin;
                }
                memcpy(&p.w,&w,sizeof w);
                if (!(w&kAsleep)) ++awake;
            }
            for (int k=0;k<2;++k) {
                m.pos[k].upload(pos.data(),n,base);
                m.move[k].upload(move.data(),n,base);
            }
            if (m.spin[0].p) m.spin[m.cur].upload(spin.data(),n,base);
            m.phase.upload(phase.data(),n,base);
            m.calm.upload(calm.data(),n,base);
            m.pressure.upload(pressure.data(),n,base);
            if (numbered) m.identity.upload(ids.data(),n,base);
            CK(cudaMemset(m.wake.p+base,0,n));
            // Recheck all potentially sleeping neighbors on the first rebuild.
            CK(cudaMemset(m.flag.p+base,1,n));
        }
        contactRows(io,count,m.cap,base,n,m.used,m.known,m.list,m.hist,m.roll,spins);
    }

    // Explicit links follow the sorted particles. Rest lengths and materials
    // come from the trusted initial scene. The high bit marks a snapped link.
    std::vector<uint32_t> known(find ? count : 0);
    for (size_t base=0;base<m.links.n;base+=chunk) {
        size_t n=std::min<size_t>(chunk,m.links.n-base);
        std::vector<LinkG> links(n);
        std::vector<uint2> ends(n);
        downloadRange(io.reading?m.initialLinks:m.links,links.data(),base,n);
        if (!io.reading) for (size_t i=0;i<n;++i)
            ends[i]=make_uint2(links[i].a,links[i].b | (links[i].rest<0 ? 0x80000000u : 0u));
        io.bytes(ends.data(),n*sizeof(uint2));
        if (io.reading) {
            for (size_t i=0;i<n;++i) {
                auto& l=links[i];
                const uint32_t a=l.a, b=l.b;                   // in the scene
                l.a=ends[i].x;
                l.b=ends[i].y&0x7fffffffu;
                StateIO::require(l.a<count && l.b<count && l.a!=l.b);
                if (find) for (auto [now,number]:{std::pair{l.a,a+1},std::pair{l.b,b+1}}) {
                    StateIO::require(!known[now] || known[now]==number);
                    known[now]=number;
                }
                if (ends[i].y>>31) { l.rest=-l.rest; ++broken; }
            }
            m.links.upload(links.data(),n,base);
        }
    }
    if (find) {
        const auto ids=numbersFrom(known);
        m.identity.upload(ids.data(),ids.size());
    }
    for (size_t base=0;base<m.wallIndices.n;base+=chunk) {
        size_t n=std::min<size_t>(chunk,m.wallIndices.n-base);
        std::vector<uint32_t> order(n);
        transferRange(io,m.wallIndices,order,base);
        if (io.reading) {
            for (auto id:order) StateIO::require(id<count);
            m.wallIndices.upload(order.data(),n,base);
        }
    }
    if (m.held.n) {
        for (auto& g:m.grips) {
            for (float* c:{&g.center.x,&g.center.y,&g.center.z}) io.range(*c,-1000.f,1000.f);
            for (float* q:{&g.rotation.x,&g.rotation.y,&g.rotation.z,&g.rotation.w}) io.range(*q,-1.001f,1.001f);
        }
        io.field(m.gripsMoved);
        std::vector<uint32_t> index(m.heldIndex.n);
        transferRange(io,m.heldIndex,index,0);
        if (io.reading) {
            for (auto i:index) StateIO::require(i<count);
            m.heldIndex.upload(index.data(),index.size());
        }
    }
    // A packed wall needs just one bit per lane in the project.
    for (size_t base=0;base<m.wall.n;base+=chunk) {
        size_t n=std::min<size_t>(chunk,m.wall.n-base);
        std::vector<BondBlock> blocks(n);
        std::vector<uint32_t> bits(n);
        downloadRange(m.wall,blocks.data(),base,n);
        if (!io.reading) for (size_t i=0;i<n;++i) for (unsigned j=0;j<32;++j)
            if (blocks[i].code[j]&BondBlock::snapped) bits[i]|=1u<<j;
        io.bytes(bits.data(),n*sizeof(uint32_t));
        if (io.reading) {
            for (size_t i=0;i<n;++i) for (unsigned j=0;j<32;++j) if ((bits[i]>>j)&1) {
                StateIO::require(blocks[i].code[j]!=0);
                blocks[i].code[j]|=BondBlock::snapped;
                ++broken;
            }
            m.wall.upload(blocks.data(),n,base);
        }
    }
    if (io.reading) {
        m.n=count;
        m.nextId=uint64_t(count)+1;
        m.last.maxY=m.knownMaxY;
        m.last.awake=awake;
        m.last.brokenLinks=broken;
        m.broken.upload(&broken,1);
        ++m.revision;
        ++m.starts;
        m.past.on=false;
        m.frameDone=0;
        m.frameMoved=true;
        if (m.identity.p && !m.numbered) m.number();
        // Rebuild transient spatial indices from the restored state.
        m.clearLinkPasses();
        m.disturb();
        m.idle=resting && !awake;
    }
}
