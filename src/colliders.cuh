// Collision queries for rigid, prescribed surfaces. Samples are in local
// meters. Pose 0 is the initial instant, pose n+1 ends substep n.
HD float3 xyz(Vec3 x) { return f3(x.x,x.y,x.z); }
HD float3 rotate(Vec4 q, float3 x, bool inverse=false) {
    const float3 axis = f3(q.x,q.y,q.z);
    const float3 t = cross3(axis,x)*2.f;
    return x + t*(inverse ? -q.w : q.w) + cross3(axis,t);
}
// Rotation vector from one orientation to the next, for the small angle of one substep.
HD float3 turned(Vec4 from, Vec4 to) {
    const float3 a = f3(from.x,from.y,from.z), b = f3(to.x,to.y,to.z);
    const float w = from.w*to.w + dot(a,b);
    return (exact(b,from.w) - exact(a,to.w) - cross3(b,a)) * (w<0 ? -2.f : 2.f);
}
// A stationary horizontal quad can use the fast sand and free-flight
// kernels. Only fold the last collider, preserving the projection order.
static FloorPlane floorPlane(const Collider& g,float radius) {
    if(!g.distance.empty() || g.deformation.size()!=4 || g.triangles.size()!=2 || g.motion.empty())return {};
    const auto& pose=g.motion.front();
    for(const auto& p:g.motion) {
        const Vec4 a=pose.rotation,b=p.rotation;
        if(a.x!=b.x || a.y!=b.y || a.z!=b.z || a.w!=b.w ||
           p.center.x!=pose.center.x || p.center.y!=pose.center.y || p.center.z!=pose.center.z)return {};
    }
    float3 v[4];
    float3 lo=f3(FLT_MAX,FLT_MAX,FLT_MAX),hi=lo*(-1.f);
    for(int k=0;k<4;++k) {
        v[k]=rotate(pose.rotation,xyz(g.deformation[k]))+xyz(pose.center);
        lo=f3(fminf(lo.x,v[k].x),fminf(lo.y,v[k].y),fminf(lo.z,v[k].z));
        hi=f3(fmaxf(hi.x,v[k].x),fmaxf(hi.y,v[k].y),fmaxf(hi.z,v[k].z));
    }
    const float eps=radius*.002f;
    if(hi.y-lo.y>eps || hi.x-lo.x<=2*eps || hi.z-lo.z<=2*eps)return {};
    unsigned corner[4];
    for(int k=0;k<4;++k) {
        const auto p=v[k];
        if(fminf(p.x-lo.x,hi.x-p.x)>eps || fminf(p.z-lo.z,hi.z-p.z)>eps)return {};
        corner[k]=1u<<((p.x>lo.x+eps)+2*(p.z>lo.z+eps));
    }
    auto mask=[&](Triangle t){return corner[t.a]|corner[t.b]|corner[t.c];};
    unsigned a=mask(g.triangles[0]),b=mask(g.triangles[1]);
    // Four distinct corners and a shared diagonal, never two overlapping faces.
    if((a|b)!=15 || ((a&b)!=9 && (a&b)!=6))return {};
    return {g.object,(lo.y+hi.y)*.5f,lo.x,hi.x,lo.z,hi.z,g.friction};
}

template<bool effects>
DEV void floorContact(const P& p,uint32_t i,uint32_t wi,float3 start,float r,Motion& m) {
    const FloorPlane& f=p.plane;
    const float3 go=m.move;
    float3 x=start+go;
    float side=start.y>=f.y?1.f:-1.f;
    float depth=r-side*(x.y-f.y);
    if(depth<=0)return;
    float3 n=f3(0,side,0);
    if(x.x<f.x0 || x.x>f.x1 || x.z<f.z0 || x.z>f.z1) {
        float3 d=x-f3(clampf(x.x,f.x0,f.x1),f.y,clampf(x.z,f.z0,f.z1));
        float dist=length(d);
        if(dist>=r)return;
        if(dist>1e-8f)n=d*(1.f/dist);
        depth=r-dist;
    }
    if constexpr(effects) {
        float vn=dot(go,n);
        if(p.fx.events && -vn*p.invDt>=p.fx.threshold)
            record(p,SurfaceImpact,i,f.object,materialOf(wi),x-n*r,n,-vn*p.invDt,length(go-n*vn)*p.invDt,0);
    }
    wall(m,f3(0,0,0),f3(0,0,0),n,depth,f.friction);
}

DEV bool inGrid(const GridG& g, Pose pose, float3 point, float margin) {
    const float3 d = point - xyz(pose.center);
    const float bound = g.bound + margin;
    if (dot(d,d)>bound*bound) return false;
    if (g.faceCount) return true;
    const float3 s = rotate(pose.rotation,d,true) - xyz(g.origin);
    return s.x>=-margin && s.x<=g.nx*g.voxel+margin &&
           s.y>=-margin && s.y<=g.ny*g.voxel+margin &&
           s.z>=-margin && s.z<=g.nz*g.voxel+margin;
}

__global__ void kSweep(P p, const float4* pos, uint8_t* wake, uint8_t* calm) {
    const uint32_t i=IDX;
    if (i>=p.n) return;
    const float4 x=pos[i];
    for (uint32_t j=0;j<p.fx.count;++j) {
        const GridG& g=p.fx.grids[j];
        const Pose pose=g.motion[min(g.last,p.seed)];
        // Import rejects travel above half a radius per step.
        if (!inGrid(g,pose,f3(x),p.rRef*(1.1f+.5f*p.window))) continue;
        // A stationary proxy must allow a bed to settle. Test the entire next
        // neighbor-list interval, including a reversal that returns to pose.
        bool moving=false;
        const uint32_t end=min(g.last,p.seed+uint32_t(p.window));
        for(uint32_t k=p.seed+1;k<=end;++k){
            const Pose next=g.motion[k];
            const float3 d=xyz(next.center)-xyz(pose.center);
            const Vec4 a=pose.rotation,b=next.rotation;
            if(dot(d,d)>0 || a.x!=b.x || a.y!=b.y || a.z!=b.z || a.w!=b.w ||
               (g.lastSample && next.sample!=pose.sample)) {
                moving=true;
                break;
            }
        }
        if(!moving)continue;
        if (__float_as_uint(x.w)&kAsleep) wake[i]=1;
        calm[i]=0;
    }
}

// Trilinear interpolation with the analytic gradient of the interpolant.
DEV bool query(const GridG& g, float3 local, float radius, float& depth, float3& normal) {
    const float3 u=(local-xyz(g.origin))*(1.f/g.voxel);
    if (u.x<0 || u.y<0 || u.z<0 || u.x>=g.nx-1 || u.y>=g.ny-1 || u.z>=g.nz-1) return false;
    int x=int(u.x),y=int(u.y),z=int(u.z),row=g.nx,plane=row*g.ny;
    float a=u.x-x,b=u.y-y,c=u.z-z;
    auto s=g.field+x+y*row+z*plane;
    float l00=lerpf(s[0],s[1],a), l10=lerpf(s[row],s[row+1],a);
    float l01=lerpf(s[plane],s[plane+1],a), l11=lerpf(s[plane+row],s[plane+row+1],a);
    float z0=lerpf(l00,l10,b), z1=lerpf(l01,l11,b);
    depth=radius-lerpf(z0,z1,c);
    if (depth<=0) return false;
    float dx=lerpf(lerpf(s[1]-s[0],s[row+1]-s[row],b),
                   lerpf(s[plane+1]-s[plane],s[plane+row+1]-s[plane+row],b),c);
    normal=f3(dx,lerpf(l10-l00,l11-l01,c),z1-z0);
    const float n2=dot(normal,normal);
    if(n2<1e-18f) return false;
    normal=normal*rsqrtf(n2);
    return true;
}

DEV float3 animatedVertex(const GridG& g,uint32_t i,float frame) {
    if(!g.lastSample)return xyz(g.vertices[i]);
    uint32_t k=min(uint32_t(frame),g.lastSample);
    float3 a=xyz(g.vertices[k*g.vertexCount+i]);
    float3 b=xyz(g.vertices[min(k+1,g.lastSample)*g.vertexCount+i]);
    return a+(b-a)*(frame-k);
}
// Evaluate the local shape at the physics tick. Reuse the closest point's
// barycentric coordinates at the preceding tick to get tangential carry too.
__device__ __noinline__ bool triangleContact(const GridG& g,float3 x,float radius,float t,float last,
                                          float& depth,float3& normal,float3& surface,float3& before) {
    float best=4.f*radius*radius;
    float3 weights{},faceNormal{},closestPoint{};
    Triangle closest{};
    bool found=false;
    for(uint32_t j=0;j<g.faceCount;j++) {
        Triangle tri=g.triangles[j];
        float3 a=animatedVertex(g,tri.a,t),b=animatedVertex(g,tri.b,t),c=animatedVertex(g,tri.c,t);
        float3 ab=b-a,ac=c-a,n=cross3(ab,ac);
        float n2=dot(n,n);
        if(n2<1e-24f)continue;
        float plane=dot(n,x-a);
        if(g.field && plane*plane>=best*n2)continue;
        float u=dot(n,cross3(x-a,ac))/n2, v=dot(n,cross3(ab,x-a))/n2;
        float3 w=f3(1-u-v,u,v);
        // For a projection inside a flat face the caller already has the
        // exact contact, including which side the particle approached from.
        if(!g.field && w.x>=0 && w.y>=0 && w.z>=0)return true;
        if(w.x<0 || w.y<0 || w.z<0){
            float3 bc=c-b;
            float s=__saturatef(dot(x-a,ab)/dot(ab,ab));
            float q=__saturatef(dot(x-a,ac)/dot(ac,ac));
            float k=__saturatef(dot(x-b,bc)/dot(bc,bc));
            float3 e0=x-a-ab*s,e1=x-a-ac*q,e2=x-b-bc*k;
            float d0=dot(e0,e0),d1=dot(e1,e1),d2=dot(e2,e2);
            w=(d0<d1 && d0<d2)?f3(1-s,s,0):(d1<d2?f3(1-q,0,q):f3(0,1-k,k));
        }
        float3 hit=a*w.x+b*w.y+c*w.z,d=x-hit;
        if(dot(d,d)>=best)continue;
        best=dot(d,d); closest=tri; weights=w; faceNormal=n*rsqrtf(n2);
        closestPoint=hit; found=true;
    }
    if(!found)return false;
    surface=closestPoint;
    float dist=sqrtf(best);
    if(!g.field) {
        // The projection missed the mesh. Only the rounded edge of a
        // grain can still touch it. Never extend the surface past the rim.
        if(dist>=radius)return false;
        depth=radius-dist;
        if(dist>1e-8f)normal=(x-surface)*(1.f/dist);
        before=surface;
        return true;
    }
    if(dot(x-surface,faceNormal)<0)dist=-dist;
    depth=radius-dist;
    if(depth<=0)return false;
    normal=fabsf(dist)>1e-8f?(x-surface)*(1.f/dist):faceNormal;
    before=animatedVertex(g,closest.a,last)*weights.x+animatedVertex(g,closest.b,last)*weights.y+
           animatedVertex(g,closest.c,last)*weights.z;
    return true;
}

DEV void surfaces(const P& p, uint32_t i, uint32_t wi, float3 pi, float ri, Motion& m) {
    for(uint32_t j=0;j<p.fx.count;++j) {
        const GridG& g=p.fx.grids[j];
        const float3 go=m.move;
        const Pose next=g.motion[min(p.seed+1,g.last)];
        if(!inGrid(g,next,pi+go,0)) continue;
        float3 x=rotate(next.rotation,pi+go-xyz(next.center),true);
        float depth;
        float3 n,surface,before;
        const Pose prev=g.motion[min(p.seed,g.last)];
        if(g.faceCount) {
            if(!g.field) {
                n=xyz(g.planeNormal);
                float d=dot(x-xyz(g.origin),n);
                // A step can carry the center through a zero-thickness face.
                // Resolve against the starting side, independent of winding.
                float3 start=rotate(prev.rotation,pi-xyz(prev.center),true);
                if(dot(start-xyz(g.origin),n)<0) { n=n*(-1.f); d=-d; }
                if(d>=ri)continue;
                depth=ri-d;
                before=surface=x-n*d;
            }
            if(!triangleContact(g,x,ri,next.sample,prev.sample,depth,n,surface,before))continue;
        } else {
            if (!query(g,x,ri,depth,n)) continue;
            before=surface=x-n*(ri-depth);
        }
        const float3 carry=xyz(next.center)-xyz(prev.center)+rotate(next.rotation,surface)-rotate(prev.rotation,before);
        const float3 normal=rotate(next.rotation,n);
        const float3 rel=go-carry;
        const float vn=dot(rel,normal);
        if (p.fx.events && -vn*p.invDt >= p.fx.threshold)
            record(p,SurfaceImpact,i,g.object,materialOf(wi),pi+go-normal*ri,normal,
                   -vn*p.invDt,length(rel-normal*vn)*p.invDt,0);
        wall(m,carry,turned(prev.rotation,next.rotation)*ri,normal,depth,g.friction);
        if(g.impulse && p.seed<g.last) {
            // Equal and opposite reaction from this one projection only.
            // The prescribed collider never reads this accumulator.
            const float massRadius=modelOf(p.fx,materialOf(wi))==Model::Snow ?
                p.fx.initialSize[p.fx.ids[i].x-1]*p.rRef*(1.f/255.f) : ri;
            const double mass=4.188790204786391 * g.referenceDensity * p.mat[materialOf(wi)].density
                              * massRadius * massRadius * massRadius;
            const double factor=mass*p.invDt;
            atomicAdd(&g.impulse->x,factor*(go.x-m.move.x));
            atomicAdd(&g.impulse->y,factor*(go.y-m.move.y));
            atomicAdd(&g.impulse->z,factor*(go.z-m.move.z));
        }
    }
}
