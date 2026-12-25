// The colliders of a scene on the GPU, for the solver and for whatever is drawn around them. Needs
// gpu.cuh and sim.h.
#pragma once
struct GridG {
    Vec3 origin;
    int nx, ny, nz;
    float voxel, bound, friction;
    uint32_t last, object;
    const float* field;
    const Pose* motion;
    const Vec3* vertices;
    const Triangle* triangles;
    uint32_t vertexCount, faceCount, lastSample;
    double3* impulse;
    float referenceDensity;
    Vec3 planeNormal;
};

// The grids point into the other buffers
inline void uploadGrids(const std::vector<Collider>& colliders, Buf<GridG>& to, Buf<float>& distances, Buf<Pose>& poses,
                        Buf<Vec3>& deformation, Buf<Triangle>& triangles, double3* impulses=nullptr, float referenceDensity=0) {
    size_t nf=0, nt=0, nv=0, ni=0;
    for (const auto& g:colliders) {
        nf+=g.distance.size(); nt+=g.motion.size();
        nv+=g.deformation.size(); ni+=g.triangles.size();
    }
    distances.alloc(nf);
    poses.alloc(nt);
    deformation.alloc(nv);
    triangles.alloc(ni);
    to.alloc(colliders.size());
    std::vector<GridG> grids;
    nf=nt=nv=ni=0;
    for (const auto& g:colliders) {
        if (g.motion.empty() || g.distance.size()!=size_t(g.nx)*g.ny*g.nz) fatal("Invalid collision grid");
        if(!g.distance.empty()) distances.upload(g.distance.data(),g.distance.size(),nf);
        poses.upload(g.motion.data(),g.motion.size(),nt);
        if(g.vertexCount) {
            deformation.upload(g.deformation.data(),g.deformation.size(),nv);
            triangles.upload(g.triangles.data(),g.triangles.size(),ni);
        }
        grids.push_back({g.origin,g.nx,g.ny,g.nz,g.voxel,g.bound,g.friction,
                         uint32_t(g.motion.size()-1),g.object,g.distance.empty()?nullptr:distances.p+nf,poses.p+nt,
                         g.vertexCount?deformation.p+nv:nullptr,g.vertexCount?triangles.p+ni:nullptr,
                         g.vertexCount,uint32_t(g.triangles.size()),
                         g.vertexCount?uint32_t(g.deformation.size()/g.vertexCount-1):0,
                         impulses?impulses+grids.size():nullptr,referenceDensity,g.planeNormal});
        nf+=g.distance.size(); nt+=g.motion.size();
        nv+=g.deformation.size(); ni+=g.triangles.size();
    }
    to.upload(grids.data(),grids.size());
}

HD float3 xyz(Vec3 x) { return f3(x.x,x.y,x.z); }
HD float3 rotate(Vec4 q, float3 x, bool inverse=false) {
    const float3 axis = f3(q.x,q.y,q.z);
    const float3 t = cross3(axis,x)*2.f;
    return x + t*(inverse ? -q.w : q.w) + cross3(axis,t);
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
