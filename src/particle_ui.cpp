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
constexpr auto clampInput=ImGuiSliderFlags_AlwaysClamp;
const char* roleOf(const ParticleObject& o) {
    return o.role==ParticleRole::Source ? "Source" : o.role==ParticleRole::Emitter ? "Emitter" : "Collider";
}
std::string label(const ParticleObject& o,int index) {
    return std::to_string(index+1)+"   "+roleOf(o)+"   "+(o.mesh?o.name():"Round");
}
}
bool ParticleEditor::settings(int maxParticles, ParticleRun* live) {
    auto& objects=setup.objects;
    if (objects.empty()) {
        ImGui::TextDisabled("Drop an OBJ or STL here, or add an emitter.");
        return false;
    }
    bool changed=false;
    ui::row("Grain size");
    changed|=ImGui::DragFloat("##Grain size", &setup.diameter,.1f,6,60,"%.1f mm",clampInput);
    ImGui::SetItemTooltip("Maximum diameter. Smaller grains give a more detailed fill.");
    ui::row("Particle limit");
    changed|=ImGui::DragInt("##Particle limit", &setup.limit,1000,1,maxParticles,"%d",clampInput);
    ImGui::SetItemTooltip("Room for all sources and emitters. Emission stops at this count. Ctrl+click to type.");
    ui::heading("Objects");
    const float remove=ImGui::CalcTextSize("Remove").x+2*ImGui::GetStyle().FramePadding.x+ImGui::GetStyle().ItemSpacing.x;
    ImGui::SetNextItemWidth(-remove);
    if (ImGui::BeginCombo("##Object",label(objects[selected],selected).c_str())) {
        for (int i=0;i<int(objects.size());++i) {
            if (ImGui::Selectable(label(objects[i],i).c_str(),i==selected)) selected=i;
            if (i==selected) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    ImGui::SameLine();
    if (ImGui::Button("Remove")) {
        objects.erase(objects.begin()+selected);
        selected=std::max(0,selected-1);
        return true;
    }
    auto& o=objects[selected];
    ImGui::PushID(selected);
    if (o.mesh) {
        int role=int(o.role);
        ui::row("Use as");
        if (ImGui::Combo("##Use as",&role,"Source\0Emitter\0Collider\0")) {
            o.role=ParticleRole(role);
            changed=true;
        }
        if (o.role==ParticleRole::Source) ImGui::TextDisabled("Fill this closed shape once.");
        if (o.role==ParticleRole::Collider) ImGui::TextDisabled("Particles bounce or slide off this mesh.");
        if (o.role==ParticleRole::Emitter) ImGui::TextDisabled("Release grains from the surface.");
    }
    if (o.role==ParticleRole::Collider) {
        ui::row("Friction");
        changed|=ImGui::SliderFloat("##Friction",&o.friction,0,1.5f,"%.2f",clampInput);
    } else {
        int wet=o.material==6;
        ui::row("Material");
        if (ImGui::Combo("##Material",&wet,"Dry sand\0Wet sand\0")) { o.material=wet?6:1; changed=true; }
    }
    ui::row(o.mesh?"Size":"Outlet width");
    changed|=ImGui::DragFloat("##size",&o.size,.005f,.02f,10,"%.3f m",clampInput);
    ImGui::SetItemTooltip(o.mesh?"Length of the longest side before rotation.":"Diameter of the round emitter.");
    float coords[]={o.center.x,o.center.y,o.center.z};
    ui::row("Position");
    if (ImGui::DragFloat3("##Position",coords,.01f,-10,10,"%.2f",clampInput)) {
        o.center={coords[0],coords[1],coords[2]};
        changed=true;
    }
    ImGui::SetItemTooltip("X, Y, Z in meters. The middle number is height.");
    ui::row("Rotation");
    changed|=ImGui::DragFloat3("##Rotation",o.rotation,1,-360,360,"%.0f",clampInput);
    ImGui::SetItemTooltip("Rotate around X, Y, Z in degrees. A round emitter points down at zero rotation.");
    if (o.role==ParticleRole::Emitter) {
        if (o.mesh) {
            changed|=ImGui::Checkbox("Follow face normals",&o.normals);
            ImGui::SetItemTooltip("Use the direction each face points. Otherwise rotation aims the entire stream.");
            if (o.normals) { ImGui::SameLine(); changed|=ImGui::Checkbox("Flip",&o.flip); }
        }
        ui::row("Grains / sec");
        bool tune=ImGui::DragInt("##Grains / sec",&o.rate,20,1,1000000,"%d",clampInput);
        ui::row("Launch speed");
        tune|=ImGui::SliderFloat("##Launch speed",&o.speed,.2f,3.f,"%.2f m/s",clampInput);
        ui::row("Spread");
        tune|=ImGui::SliderFloat("##Spread",&o.spread,0,60,"%.0f deg",clampInput);
        if (live) for (auto& stream:live->streams) {
            if (stream.source!=selected+1) continue;
            if (tune) stream.tune(o);
            if (stream.rate<uint32_t(o.rate))
                ui::note(ui::kWarn,("Flow capped at "+std::to_string(stream.rate)+"/s. Widen the outlet or increase launch speed.").c_str());
        }
        if (ImGui::TreeNode("Timing")) {
            ui::row("Start after");
            changed|=ImGui::DragFloat("##Start after",&o.start,.05f,0,600,"%.2f s",clampInput);
            ui::row("Duration");
            changed|=ImGui::DragFloat("##Duration",&o.duration,.05f,0,600,"%.2f s",clampInput);
            ImGui::TextDisabled("Zero duration runs until full.");
            ImGui::TreePop();
        }
    }
    ImGui::PopID();
    return changed;
}

void ParticleEditor::overlay(const View& view,bool editing) const {
    if (!guides && !editing) return;
    auto* draw=ImGui::GetBackgroundDrawList();
    auto size=ImGui::GetIO().DisplaySize;
    float focal=.5f*size.y/std::tan(.5f*view.fovY);
    auto project=[&](Vec3 p,ImVec2& result) {
        auto dot=[&](Vec3 d){return (p.x-view.eye.x)*d.x+(p.y-view.eye.y)*d.y+(p.z-view.eye.z)*d.z;};
        float z=dot(view.fwd);
        if (z<.02f) return false;
        result={size.x*.5f+focal*dot(view.right)/z,size.y*.5f-focal*dot(view.up)/z};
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
            if (project(a,x) && project(b,y)) draw->AddLine(x,y,tint,width);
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
        if (editing && i==selected) {
            ImVec2 p;
            if (project(o.center,p)) {
                draw->AddCircleFilled(p,3,color);
                draw->AddText({p.x+9,p.y-17},color,roleOf(o));
                line({o.center.x,0,o.center.z},o.center,IM_COL32(255,255,255,80));
            }
        }
    }
}
