// Geometry only. Never follow material library, texture or other file references.
#include "mesh.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace {
constexpr size_t maxFaces = 250000, maxVertices = 750000;
using Face = std::array<uint32_t, 3>;
void check(bool ok, const char* reason) { if (!ok) throw std::runtime_error(reason); }
Vec3 sub(Vec3 a, Vec3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
Vec3 cross(Vec3 a, Vec3 b) { return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
float dot(Vec3 a, Vec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }

struct Reader {
    ParticleMesh mesh;
    // STL has no shared vertices. Some OBJ exporters also split UV seams.
    std::map<std::array<float, 3>, uint32_t> welded;
    uint32_t point(Vec3 p) {
        for (float x : {p.x,p.y,p.z})
            check(std::isfinite(x) && std::abs(x) < 1e12f, "Invalid coordinates. Check the mesh scale.");
        auto [it, added] = welded.try_emplace({p.x,p.y,p.z}, uint32_t(mesh.points.size()));
        if (added) mesh.points.push_back(p);
        return it->second;
    }
    void triangle(uint32_t a, uint32_t b, uint32_t c) {
        check(a!=b && b!=c && c!=a, "A face has repeated vertices. Clean up the mesh and export again.");
        check(mesh.faces.size() < maxFaces, "Use a simpler mesh with at most 250,000 triangles.");
        mesh.faces.push_back({a,b,c});
    }

    // Clip ears on the dominant projection so concave OBJ faces don't fill their cutouts.
    void polygon(std::vector<uint32_t> ids) {
        if (ids.size()>3 && ids.front()==ids.back()) ids.pop_back();
        check(ids.size()>=3, "A face needs at least three vertices.");
        const auto& v=mesh.points;
        if (ids.size()>3) {
            Vec3 n{}, origin=v[ids[0]];
            for (size_t i=1; i+1<ids.size(); ++i) {
                auto d=cross(sub(v[ids[i]],origin),sub(v[ids[i+1]],origin));
                n.x+=d.x; n.y+=d.y; n.z+=d.z;
            }
            float m=std::max({std::abs(n.x),std::abs(n.y),std::abs(n.z)});
            check(m>0, "A face has no area. Triangulate the mesh before exporting.");
            n={std::abs(n.x)==m ? n.x/m : 0, std::abs(n.y)==m ? n.y/m : 0, std::abs(n.z)==m ? n.z/m : 0};
            auto side=[&](uint32_t a,uint32_t b,uint32_t c) {
                return dot(n,cross(sub(v[b],v[a]),sub(v[c],v[a])));
            };
            while (ids.size()>3) {
                bool found=false;
                for (size_t i=0;i<ids.size();++i) {
                    uint32_t a=ids[(i+ids.size()-1)%ids.size()], b=ids[i], c=ids[(i+1)%ids.size()];
                    if (side(a,b,c)<=0) continue;
                    bool clear=true;
                    for (auto p:ids) {
                        if (p==a || p==b || p==c) continue;
                        if (side(a,b,p)>=0 && side(b,c,p)>=0 && side(c,a,p)>=0) { clear=false; break; }
                    }
                    if (!clear) continue;
                    triangle(a,b,c);
                    ids.erase(ids.begin()+i);
                    found=true;
                    break;
                }
                check(found, "Cannot triangulate this face. Export a triangulated OBJ.");
            }
        }
        triangle(ids[0],ids[1],ids[2]);
    }

    void obj(std::istream& in) {
        std::vector<uint32_t> indices;
        std::string line, tag, word;
        for (size_t row=1;std::getline(in,line);++row) {
            if (row==1 && line.starts_with("\xef\xbb\xbf")) line.erase(0,3);
            if (auto comment=line.find('#');comment!=std::string::npos) line.resize(comment);
            std::istringstream fields(line);
            if (!(fields>>tag)) continue;
            try {
                if (tag=="v") {
                    Vec3 p;
                    check(bool(fields>>p.x>>p.y>>p.z),"Invalid vertex.");
                    check(indices.size()<maxVertices,"Too many vertices. Simplify the mesh.");
                    indices.push_back(point(p));
                } else if (tag=="f") {
                    std::vector<uint32_t> face;
                    while (fields>>word) {
                        int id;
                        auto end=word.data()+std::min(word.find('/'),word.size());
                        auto result=std::from_chars(word.data(),end,id);
                        check(result.ec==std::errc() && result.ptr==end && id!=0,"Invalid face index.");
                        const int at=id>0 ? id-1 : int(indices.size())+id;
                        check(at>=0 && size_t(at)<indices.size(),"Face references a missing vertex.");
                        check(face.size()<512,"Triangulate large faces before exporting.");
                        face.push_back(indices[at]);
                    }
                    polygon(std::move(face));
                }
            } catch (const std::runtime_error& e) {
                throw std::runtime_error("OBJ line "+std::to_string(row)+". "+e.what());
            }
        }
    }

    void stl(std::istream& in, uint64_t bytes) {
        // Windows targets are little-endian. The binary header can start with "solid".
        uint32_t count=0;
        if (bytes>=84) {
            in.seekg(80);
            in.read(reinterpret_cast<char*>(&count),4);
        }
        if (bytes==84ull+50ull*count) {
            check(count<=maxFaces,"Use a simpler STL with at most 250,000 triangles.");
            for (uint32_t i=0; i<count; ++i) {
                char record[50];
                check(bool(in.read(record,sizeof(record))),"Incomplete binary STL.");
                Face face{};
                for (int j=0;j<3;++j) {
                    Vec3 p;
                    std::memcpy(&p,record+12+12*j,12);
                    face[j]=point({p.x,p.z,-p.y});
                }
                triangle(face[0],face[1],face[2]);
            }
            return;
        }
        in.clear(); in.seekg(0);
        std::string line, tag;
        Face face{};
        int part=0;
        bool facet=false;
        while (std::getline(in,line)) {
            check(line.find('\0')==std::string::npos,"Damaged binary STL. Re-export the file.");
            std::istringstream fields(line);
            if (!(fields>>tag)) continue;
            if (tag=="facet") {
                check(!facet, "Incomplete STL triangle.");
                facet=true;
            } else if (tag=="vertex") {
                Vec3 p;
                check(facet && part<3 && bool(fields>>p.x>>p.y>>p.z),"Invalid STL vertex.");
                face[part++]=point({p.x,p.z,-p.y});
            } else if (tag=="endfacet") {
                check(facet && part==3, "Incomplete STL triangle.");
                triangle(face[0],face[1],face[2]);
                facet=false; part=0;
            }
        }
        check(!facet,"Incomplete STL triangle.");
    }
    void finish(bool normalized=false) {
        check(!mesh.faces.empty(),"No faces found. Export a mesh with triangles or polygons.");
        // Ignore stray vertices when fitting the model and sizing the collision grid.
        std::vector<uint32_t> remap(mesh.points.size(),UINT32_MAX);
        std::vector<Vec3> points;
        std::map<std::pair<uint32_t,uint32_t>,unsigned> edges;
        for (auto& f:mesh.faces) {
            for (auto& id:f) {
                if (remap[id]==UINT32_MAX) {
                    remap[id]=uint32_t(points.size());
                    points.push_back(mesh.points[id]);
                }
                id=remap[id];
            }
            for (int i=0;i<3;++i) ++edges[std::minmax(f[i],f[(i+1)%3])];
        }
        mesh.closed=std::all_of(edges.begin(),edges.end(),[](const auto& e){return e.second==2;});
        mesh.points=std::move(points);
        Vec3 lo=mesh.points.front(), hi=lo;
        for (auto p:mesh.points) {
            lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
            hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
        }
        const float span=std::max({hi.x-lo.x,hi.y-lo.y,hi.z-lo.z});
        check(span>1e-12f,"This mesh is too small. Check its scale.");
        if (!normalized) for (auto& p:mesh.points) p={(p.x-lo.x-(hi.x-lo.x)/2)/span,(p.y-lo.y-(hi.y-lo.y)/2)/span,(p.z-lo.z-(hi.z-lo.z)/2)/span};
        Vec3 normal{};
        const auto& v=mesh.points;
        for (auto f:mesh.faces) {
            auto n=cross(sub(v[f[1]],v[f[0]]),sub(v[f[2]],v[f[0]]));
            check(dot(n,n)>1e-24f, "A triangle has no area. Clean up the mesh and export again.");
            if (dot(n,n)>dot(normal,normal)) normal=n;
        }
        auto origin=v[mesh.faces[0][0]];
        mesh.flat=std::all_of(v.begin(),v.end(),[&](Vec3 p){
            return std::abs(dot(sub(p,origin),normal)) < 1e-6f*std::sqrt(dot(normal,normal));
        });
    }
};
}

void validateProjectMesh(ParticleMesh& mesh) {
    for (auto p:mesh.points)
        check(std::abs(p.x)<=.501f && std::abs(p.y)<=.501f && std::abs(p.z)<=.501f, "Invalid saved mesh size.");
    for (auto f:mesh.faces) for (auto index:f)
        check(index<mesh.points.size(), "A saved mesh is missing a vertex.");
    Reader reader;
    reader.mesh=std::move(mesh);
    reader.finish(true);
    mesh=std::move(reader.mesh);
}

std::shared_ptr<const ParticleMesh> readParticleMesh(const std::filesystem::path& file) {
    auto extension=file.extension().string();
    for (char& c:extension) if (c>='A' && c<='Z') c+='a'-'A';
    check(extension==".obj" || extension==".stl", "Choose a Wavefront OBJ or STL file.");
    std::ifstream in(file,std::ios::binary|std::ios::ate);
    check(bool(in),"Could not open this file. Check that it is available on this PC.");
    const auto size=in.tellg();
    check(size>0 && size<=64*1024*1024,"Choose a nonempty mesh up to 64 MB. Try a simpler export.");
    in.seekg(0);
    Reader reader;
    if (extension==".obj") reader.obj(in);
    else reader.stl(in,uint64_t(size));
    reader.finish();
    auto name=file.filename().u8string();
    reader.mesh.name.assign(name.begin(),name.end());
    return std::make_shared<ParticleMesh>(std::move(reader.mesh));
}
