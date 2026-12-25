#include "particle_ui.h"
#include "ui.h"
#define NOMINMAX
#define GLFW_INCLUDE_NONE
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>
#include <commdlg.h>
#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

std::filesystem::path chooseMesh(GLFWwindow* window) {
    if (!window) return {};
    wchar_t path[32768]{};
    OPENFILENAMEW dialog{sizeof(OPENFILENAMEW)};
    dialog.hwndOwner=glfwGetWin32Window(window);
    dialog.lpstrTitle=L"Import mesh";
    dialog.lpstrFilter=L"Wavefront OBJ and STL\0*.obj;*.stl\0Wavefront OBJ\0*.obj\0STL\0*.stl\0";
    dialog.lpstrFile=path;
    dialog.nMaxFile=DWORD(std::size(path));
    dialog.Flags=OFN_EXPLORER|OFN_FILEMUSTEXIST|OFN_PATHMUSTEXIST|OFN_NOCHANGEDIR;
    if (GetOpenFileNameW(&dialog)) return path;
    if (CommDlgExtendedError()) throw std::runtime_error("Could not open the file picker. Drop an OBJ or STL into the window.");
    return {};
}

bool ParticleEditor::addMesh(const std::filesystem::path& path, std::string& warning) {
    if (path.empty()) return false;
    try {
        ParticleObject obj;
        obj.mesh=readParticleMesh(path);
        if (obj.mesh->closed) obj.role=ParticleRole::Source;
        else if (obj.mesh->flat && obj.mesh->faces.size()<=1024) obj.role=ParticleRole::Collider;
        else obj.normals=true;
        const bool collider=obj.role==ParticleRole::Collider;
        obj.size=collider ? 1.25f : .75f;
        obj.center.y=collider ? .55f : 1.3f;
        setup.objects.push_back(std::move(obj));
        selected=int(setup.objects.size())-1;
        return true;
    } catch (const std::exception& e) {
        warning=e.what();
        return false;
    }
}
void ParticleEditor::addNozzle() {
    ParticleObject obj;
    // Separate multiple nozzles by default.
    int n=0;
    for (auto& other:setup.objects) if (!other.mesh) ++n;
    if (n) obj.center.x=std::clamp(.4f*((n+1)/2)*(n%2 ? 1.f : -1.f),-10.f,10.f);
    for (auto& other:setup.objects) if (other.mesh) {
        for (auto p:other.vertices()) obj.center.y=std::max(obj.center.y,std::min(10.f,p.y+.25f));
    }
    setup.objects.push_back(obj);
    selected=int(setup.objects.size())-1;
}

namespace {
const char* roleOf(const ParticleObject& o) {
    return o.role==ParticleRole::Source ? "Source" : o.role==ParticleRole::Emitter ? "Emitter" : "Collider";
}
}
// Tells objects with the same name apart
std::string ParticleEditor::label(int index) const {
    const std::string name=setup.objects[index].name();
    int same=1;
    for (int i=0;i<index;++i) same+=setup.objects[i].name()==name;
    return same>1 ? name+" "+std::to_string(same) : name;
}
bool ParticleEditor::sceneRows(int maxParticles) {
    bool changed=ui::rowDrag("Grain size",&setup.diameter,.1f,6,60,"%.1f mm","Maximum diameter. Smaller grains give a more detailed fill.");
    changed|=ui::rowDrag("Particle limit",&setup.limit,1000,1,maxParticles,"Room for all sources and emitters. Emission stops at this count. Double-click to type.");
    return changed;
}
bool ParticleEditor::objectRows(ParticleRun* live) {
    auto& o=setup.objects[selected];
    bool changed=false;
    if (ui::beginRows("object")) {
        if (o.mesh) {
            int role=int(o.role);
            static constexpr const char* help[]={"Fills this closed shape with grains once.","Releases grains from the surface.",
                                                 "Grains bounce or slide off this mesh."};
            if (ui::rowChoice("Use as",&role,"Source\0Emitter\0Collider\0",help[role])) {
                o.role=ParticleRole(role);
                changed=true;
            }
        }
        if (o.role==ParticleRole::Collider) changed|=ui::row("Friction",&o.friction,0,1.5f,"%.2f");
        else {
            int wet=o.material==6;
            if (ui::rowChoice("Material",&wet,"Dry sand\0Wet sand\0")) { o.material=wet?6:1; changed=true; }
        }
        ui::endRows();
    }
    if (ui::section("Shape and place") && ui::beginRows("place")) {
        changed|=ui::rowDrag(o.mesh?"Size":"Outlet width",&o.size,.005f,.02f,10,"%.3f m",
                             o.mesh?"Length of the longest side before rotation.":"Diameter of the round emitter.");
        changed|=ui::rowDrag3("Position",&o.center.x,.01f,-10,10,"%.2f","X, Y, Z in meters. The middle number is height.");
        changed|=ui::rowDrag3("Rotation",o.rotation,1,-360,360,"%.0f",
                              "Degrees around X, Y, Z. A round emitter points down at zero rotation.");
        ui::endRows();
    }
    if (o.role!=ParticleRole::Emitter) return changed;
    if (ui::section("Flow")) {
        bool tune=false;
        if (ui::beginRows("flow")) {
            tune|=ui::rowDrag("Grains / sec",&o.rate,20,1,1000000);
            tune|=ui::row("Launch speed",&o.speed,.2f,3.f,"%.2f m/s");
            tune|=ui::row("Spread",&o.spread,0,60,"%.0f deg");
            if (o.mesh) {
                changed|=ui::row("Follow normals",&o.normals,"Grains leave in the direction that each face points. Otherwise rotation aims the entire stream.");
                if (o.normals) changed|=ui::row("Flip direction",&o.flip,"For meshes whose faces point the other way.");
            }
            ui::endRows();
        }
        if (live && tune) for (auto& stream:live->streams)
            if (stream.source==selected+1) stream.tune(o);
    }
    if (ui::section("Timing",false) && ui::beginRows("timing")) {
        changed|=ui::rowDrag("Start after",&o.start,.05f,0,600,"%.2f s");
        changed|=ui::rowDrag("Duration",&o.duration,.05f,0,600,o.duration>0?"%.2f s":"Until full","Zero runs until the scene is full.");
        ui::endRows();
    }
    return changed;
}
void ParticleEditor::remove() {
    setup.objects.erase(setup.objects.begin()+selected);
    selected=std::max(0,selected-1);
}

void ParticleEditor::overlay(const View& view,const Area& area,bool editing,bool highlight) const {
    if (!guides && !editing) return;
    auto* draw=ImGui::GetBackgroundDrawList();
    draw->PushClipRect({area.x,area.y},{area.x+area.width,area.y+area.height},true);
    float focal=.5f*area.height/std::tan(.5f*view.fovY);
    auto project=[&](Vec3 p,ImVec2& result) {
        auto dot=[&](Vec3 d){return (p.x-view.eye.x)*d.x+(p.y-view.eye.y)*d.y+(p.z-view.eye.z)*d.z;};
        float z=dot(view.fwd);
        if (z<.02f) return false;
        result={area.x+area.width*.5f+focal*dot(view.right)/z,area.y+area.height*.5f-focal*dot(view.up)/z};
        return true;
    };
    for (int i=0;i<int(setup.objects.size());++i) {
        auto& o=setup.objects[i];
        if (!editing && o.role!=ParticleRole::Emitter) continue;
        const ImU32 color=o.role==ParticleRole::Emitter ? IM_COL32(126,231,183,220) :
            o.role==ParticleRole::Collider ? IM_COL32(91,200,235,200) : IM_COL32(255,197,103,210);
        auto world=[&](Vec3 p) {
            auto q=o.rotate({p.x*o.size,p.y*o.size,p.z*o.size});
            return Vec3{o.center.x+q.x,o.center.y+q.y,o.center.z+q.z};
        };
        auto line=[&](Vec3 a,Vec3 b,ImU32 tint,float width=1.f) {
            ImVec2 x,y;
            if (project(a,x) && project(b,y)) draw->AddLine(x,y,tint,ui::px(width));
        };
        if (o.mesh) {
            auto& v=o.mesh->points;
            // Bound CPU and overlay work for high-poly exports.
            size_t stride=(o.mesh->faces.size()+599)/600;
            for (size_t k=0;k<o.mesh->faces.size();k+=stride) {
                auto [a,b,c]=o.mesh->faces[k];
                auto x=world(v[a]),y=world(v[b]),z=world(v[c]);
                const ImU32 tint=color&IM_COL32(255,255,255,editing ? 127 : 63);
                line(x,y,tint); line(y,z,tint); line(z,x,tint);
            }
        } else {
            Vec3 last=world({.5f,0,0});
            for (int j=1;j<=48;++j) {
                float angle=j*6.2831853f/48;
                Vec3 p=world({.5f*std::cos(angle),0,.5f*std::sin(angle)});
                line(last,p,color,2);
                last=p;
            }
        }
        if (o.role==ParticleRole::Emitter && (!o.mesh || !o.normals)) {
            float length=.22f/o.size;
            auto end=world({0,-length,0});
            line(o.center,end,color,2);
            for (float s:{-.2f,.2f}) line(world({s*length,-.78f*length,0}),end,color,2);
        }
        if (editing && highlight && i==selected) {
            ImVec2 p;
            if (project(o.center,p)) {
                draw->AddCircleFilled(p,ui::px(3),color);
                draw->AddText({p.x+ui::px(9),p.y-ui::px(30)},color,roleOf(o));
                line({o.center.x,0,o.center.z},o.center,IM_COL32(255,255,255,80));
            }
        }
    }
    draw->PopClipRect();
}
