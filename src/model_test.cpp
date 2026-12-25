#include "catalog.h"
#include "constitutive.h"
#include "fatal.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

static void check(bool ok,const char* message) {
    if(!ok) throw std::runtime_error(message);
}

// Isolate strain history from lattice shape, discretization and impact speed.
// Compare responses with analytical solutions where they exist.
static double foamCycle(int mmPerMinute,float unload) {
    // AGC Fig. 4, 50 mm specimen, 75% compression, triangular ramp.
    // A platen can push, never pull. Report the ratio of loop area to
    // loading area. Normalized stress cancels in this ratio.
    int n=375*6*1920/mmPerMinute;
    float m=0,peak=0;
    double in=0,out=0;
    for(int j=0;j<2;j++)for(int i=1;i<=n;i++) {
        float e=.75f*(j?n-i:i)/n;
        float force=std::max(0.f,-law::foam(-e,m,peak,1.f/1920,unload));
        (j?out:in)+=force;
    }
    return 1.-out/in;
}

static void laws() {
    const float dt=1.f/1920;
    float e=0;
    for(int i=0;i<1920;++i)e=law::compact(e,.01f,dt);
    check(e==0,"Snow flowed below yield");
    for(int i=0;i<1920;++i)e=law::compact(e,.06f,dt);
    float first=e;
    for(int i=0;i<19200;++i)e=law::compact(e,0,dt);
    check(e==first && e>0,"Snow did not preserve compaction during unloading");
    for(int i=0;i<1920;++i)e=law::compact(e,.06f,dt);
    check(e>first && e-first<first,"Snow hardening failed");
    printf("snow radius loss after two 1 s holds at squeeze 0.06: %.5f %.5f\n",first,e);
    for(int i=0;i<1920;++i)e=law::compact(e,1,dt);
    check(e==law::cap,"Snow cap failed");

    check(law::shearStress(0,400)==400,"Mud flowed below its yield stress");
    // The mixture that was measured
    float a=law::shearStress(2.5f,4.758f),b=law::shearStress(25,4.758f);
    check(std::abs(a-(4.758f+4.588f*std::pow(2.5f,.396f)))<1e-4f && b>a && b/a<10,"Mud stress or shear thinning failed");
    printf("mud stress at 2.5 and 25 /s: %.4f %.4f Pa\n",a,b);
    const float move=law::contactMove(.01f,.008f,dt,law::rho);
    check(move>0 && std::abs(law::contactMove(.01f,.008f,dt,2*law::rho)/move-.5f)<1e-5f &&
          std::abs(law::contactMove(.01f,.008f,2*dt,law::rho)/move-4)<1e-4f,"Mud stress does not scale with mass or time");

    float maxStress=0;
    for(float speed:{.01f,.1f}) {
        float memory=0, peak=0, held=0;
        int n=int(std::round(.03f/speed/dt));
        for(int i=1;i<=n;++i)peak=law::slime(.30f*i/n,memory,dt);
        check(peak>maxStress && peak<law::tearStress,"Slime rate response failed");
        maxStress=peak;
        for(int i=0;i<9600;++i){
            held=law::slime(.30f,memory,dt);
            if(i==191) {
                float eq=.30f*law::equilibrium;
                check(std::abs((held-eq)/(peak-eq)-std::exp(-1.f))<.0003f,"Slime time constant failed");
            }
        }
        printf("slime 100 mm gauge, extension 30 mm at %.3f m/s: peak %.6f, held 5 s %.6f (normalized)\n",
               speed,peak,held);
        check(std::abs(held-.30f*law::equilibrium)<.00002f,"Slime did not relax");
    }
    float memory=0,peak=0,workIn=0,workOut=0;
    for(int step=0;step<2;step++)for(int i=1;i<=1920;i++){
        float strain=.5f*i/1920;
        float stress=std::max(0.f,-law::foam(step?strain-.5f:-strain,memory,peak,dt));
        (step?workOut:workIn)+=stress*(.5f/1920);
    }
    check(workIn>workOut && workOut>0 && memory>0,"Missing foam hysteresis");
    float start=memory;
    for(int i=0;i<57600;++i)law::foam(0,memory,peak,dt);
    check(memory<1.e-6f,"Foam recovery failed");
    printf("foam loading/unloading work %.5f %.5f (normalized), internal strain %.6f -> %.8f\n",
           workIn,workOut,start,memory);
    double low=foamCycle(300,0),high=foamCycle(300,1);
    double fitted=(.340-low)/(high-low);
    double fast=foamCycle(300,law::unloading),slow=foamCycle(50,law::unloading);
    printf("foam unloading coefficient %.6f, hysteresis 300 mm/min %.3f%% (34.0%%), 50 mm/min %.3f%% (25.9%%)\n",
           fitted,100*fast,100*slow);
    check(std::abs(law::unloading-fitted)<.0002 && std::abs(slow/.259-1)<.15,
          "Foam scalar cycle regression");
}

// One pair per model. Load cases use deliberately pre-strained links to
// exercise rupture, compression, friction, metadata and reset in CUDA.
static void gpu(unsigned key) {
    Scene scene;
    scene.boxMin={-1,0,-1}; scene.boxMax={1,2,1};
    const auto& entry=*presetByKey(key);
    const bool linked=key>=14;
    scene.mat[0]=entry.value();
    scene.matCount=1;
    scene.substeps=entry.steps;
    scene.eventCapacity=128;
    scene.source={2,2};
    float gap=key==14?.032f:key==15?.012f:key==12?.011f:.0199f;
    scene.pos={{0,1,0,.01f},{gap,1,0,.01f}};
    scene.vel={{0,0,0,0},{0,key==13?.1f:0.f,0,0}};
    scene.phase={makePhase(0,0,10),makePhase(0,0,10)};
    if(linked)scene.links.push_back({0,1,.02f,0});
    scene.groupStart={0,unsigned(scene.links.size())};
    Sim sim;
    sim.load(scene,true);
    SimParams p;
    p.gravity=0;
    p.reproducible=true;
    p.dt=1.f/(60*entry.steps);
    p.mat[0]=scene.mat[0];
    std::vector<ParticleSample> ref;
    for(int run=0;run<2;run++){
        if(run)sim.reset();
        std::vector<ParticleSample> samples;
        sim.snapshot(samples,true);
        check(std::abs(samples[0].radius-.01f)<1.e-7f,"Reset radius");
        sim.step(p,1);
        sim.snapshot(samples,true);
        if(key==13) {
            // The normal is evaluated at the predicted position. Resolve
            // velocity in its tangent plane to remove the normal impulse.
            float slope=.1f*p.dt/gap;
            auto tangent=[&](Vec3 v) {return v.y-v.x*slope;};
            float a=tangent(samples[0].velocity),b=tangent(samples[1].velocity);
            float expected=.5f*law::contactMove(.01f,.01f,p.dt,law::rho)*law::shearStress(.1f/.02f,p.mat[0].yield)/p.dt;
            float quantum=.01f/524288/p.dt;
            printf("mud tangent transfer %.7f m/s, target %.7f m/s\n",a,expected);
            check(a>0 && std::abs(a-expected)<quantum && std::abs(a+b-.1f)<2*quantum,
                  "Mud shear transfer or momentum failed");
        }
        if(key==15)check(samples[1].velocity.x>0,"Foam link failed to resist compression");
        sim.step(p,entry.steps-1);
        sim.finish();
        sim.snapshot(samples,true);
        if(key==12)check(samples[0].radius<.00999f,"Missing permanent snow strain");
        if(key==14){
            std::vector<SimEvent> events;
            check(!sim.readEvents(events) && sim.stats().brokenLinks==1,"Slime did not separate");
            check(std::count_if(events.begin(),events.end(),[](const SimEvent& x){
                return x.type==Fracture && x.step==1 && std::abs(x.strain-.6f)<.001f;
            })==1,"Missing or repeated rupture event");
        }
        check(!sim.stats().badParticles,"Invalid particle state");
        if(!run)ref=samples;
        else check(!memcmp(samples.data(),ref.data(),2*sizeof(ParticleSample)),"State leaked across reset");
    }
    printf("%s CUDA pair and reset passed\n",entry.name);
}
int main() try {
    setFatalQuiet(true);
    laws();
    for(unsigned key=12;key<=15;++key)gpu(key);
} catch(const std::exception& e) {fprintf(stderr,"%s\n",e.what());return 1;}
