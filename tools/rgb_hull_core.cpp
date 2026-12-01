// RGB rasterization and silhouette carving for MPSVV. Compile as a C++17 shared library.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using V3 = std::array<double,3>;
using U3 = std::array<int,3>;
struct Pixel { double u,v,z; };
struct View {
    const double *p;
    Pixel project(double x,double y,double z) const {
        const double a=p[0]*x+p[1]*y+p[2]*z+p[3];
        const double b=p[4]*x+p[5]*y+p[6]*z+p[7];
        const double c=p[8]*x+p[9]*y+p[10]*z+p[11];
        return {a/c,b/c,c};
    }
};
struct Image {
    View view;
    int w,h;
    const unsigned char *rgb;
    std::vector<int> integral;
    std::vector<float> depth;
    int sum(int l,int t,int r,int b) const {
        const int stride=w+1;
        return integral[(b+1)*stride+r+1]-integral[t*stride+r+1]
              -integral[(b+1)*stride+l]+integral[t*stride+l];
    }
};
const int DX[6]={-1,1,0,0,0,0},DY[6]={0,0,-1,1,0,0},DZ[6]={0,0,0,0,-1,1};
struct Surface {U3 i;};
#pragma pack(push,1)
struct Point {float x,y,z; unsigned char r,g,b;};
#pragma pack(pop)
}

// Camera records are 3x4 P=K[R|t], followed by fx,fy,cx,cy. Camera Z is forward.
extern "C" void rgb_render(int n,const float *xyz,const unsigned char *rgb,int faces,const int *tri,
                           int w,int h,const double *camera,unsigned char *out) {
    const View cam{camera};
    std::vector<Pixel> projected(n);
    for(int i=0;i<n;i++) projected[i]=cam.project(xyz[i*3],xyz[i*3+1],xyz[i*3+2]);
    std::vector<float> depth(w*h,std::numeric_limits<float>::infinity());
    std::fill(out,out+size_t(w)*h*3,0);
    for(int f=0;f<faces;f++){
        int ai=tri[f*3],bi=tri[f*3+1],ci=tri[f*3+2];
        auto a=projected[ai],b=projected[bi],c=projected[ci];
        if(std::min({a.z,b.z,c.z})<.05) continue;
        auto l=std::max(0,int(std::ceil(std::min({a.u,b.u,c.u})-.5)));
        auto r=std::min(w-1,int(std::floor(std::max({a.u,b.u,c.u})-.5)));
        auto t=std::max(0,int(std::ceil(std::min({a.v,b.v,c.v})-.5)));
        auto bot=std::min(h-1,int(std::floor(std::max({a.v,b.v,c.v})-.5)));
        if(l>r || t>bot) continue;
        double det=(b.v-c.v)*(a.u-c.u)+(c.u-b.u)*(a.v-c.v);
        if(std::abs(det)<1e-12) continue;
        for(int y=t;y<=bot;++y) for(int x=l;x<=r;++x){
            double ux=x+.5-c.u,vy=y+.5-c.v;
            double wa=((b.v-c.v)*ux+(c.u-b.u)*vy)/det;
            double wb=((c.v-a.v)*ux+(a.u-c.u)*vy)/det;
            double wc=1-wa-wb;
            if(std::min({wa,wb,wc})< -1e-9) continue;
            double az=wa/a.z,bz=wb/b.z,cz=wc/c.z, z=1./(az+bz+cz);
            int pix=y*w+x;
            if(z>=depth[pix]) continue;
            depth[pix]=float(z);
            for(int k=0;k<3;k++) out[pix*3+k]=static_cast<unsigned char>(std::lround(
                std::clamp(z*(az*rgb[ai*3+k]+bz*rgb[bi*3+k]+cz*rgb[ci*3+k]),0.,255.)));
        }
    }
}

// Entire reconstruction is a function of RGB, camera matrices and fixed bounds.
extern "C" int rgb_carve(int nv,const double *cameras,const unsigned char *rgb,
                         int w,int h,double pitch,const char *path) {
    try {
        std::vector<Image> views;
        for(int k=0;k<nv;k++) {
            Image im{{cameras+16*k},w,h,rgb+size_t(k)*w*h*3,
                     std::vector<int>((w+1)*(h+1)),std::vector<float>(w*h,1e20f)};
            for(int y=0;y<h;y++){
                int row=0;
                for(int x=0;x<w;x++){
                    const auto *q=im.rgb+3*(y*w+x);
                    row+=bool(q[0]||q[1]||q[2]);
                    im.integral[(y+1)*(w+1)+x+1]=im.integral[y*(w+1)+x+1]+row;
                }
            }
            views.push_back(std::move(im));
        }
        const V3 lo{-3.2,-11.2,-.64};
        const U3 extent{int(std::ceil(34.56/pitch)),int(std::ceil(22.4/pitch)),int(std::ceil(7.04/pitch))};
        const int coarse=int(std::lround(.32/pitch));
        if(coarse<=0||(coarse&(coarse-1))) throw std::runtime_error("pitch must divide 0.32 m by a power of two");
        std::vector<U3> cells;
        for(int x=0;x<extent[0];x+=coarse) for(int y=0;y<extent[1];y+=coarse)
          for(int z=0;z<extent[2];z+=coarse) cells.push_back({x,y,z});
        for(int s=coarse;s>=1;s/=2){
            std::vector<U3> next;
            double half=.5*s*pitch, radius=std::sqrt(3.)*half;
            for(auto &idx:cells){
                double x=lo[0]+idx[0]*pitch+half,y=lo[1]+idx[1]*pitch+half,z=lo[2]+idx[2]*pitch+half;
                bool keep=true; int hits=0;
                for(const auto& im:views){
                    auto q=im.view.project(x,y,z);
                    if(s==1){
                        if(q.z<=0||q.u<0||q.v<0||q.u>=w||q.v>=h)continue;
                        auto px=im.rgb+(int(q.v)*w+int(q.u))*3;
                        if(!(px[0]||px[1]||px[2])){keep=false;break;}
                        ++hits;
                    }else{
                        if(q.z<=radius)continue;
                        const double *p=im.view.p;
                        double du=radius*(p[12]+std::abs(q.u-p[14]))/(q.z-radius);
                        double dv=radius*(p[13]+std::abs(q.v-p[15]))/(q.z-radius);
                        double left=q.u-du,right=q.u+du,top=q.v-dv,bottom=q.v+dv;
                        // A partially out-of-frustum box can contain ignored leaf observations.
                        if(left<0||top<0||right>=w||bottom>=h)continue;
                        if(!im.sum(int(left),int(top),int(right),int(bottom))){keep=false;break;}
                    }
                }
                if(!keep)continue;
                if(s==1){if(hits>=3)next.push_back(idx);}
                else {
                    int sub=s/2;
                    for(int i:{0,sub})for(int j:{0,sub})for(int k:{0,sub})
                      next.push_back({idx[0]+i,idx[1]+j,idx[2]+k});
                }
            }
            cells.swap(next);
        }
        if(cells.empty())throw std::runtime_error("Empty reconstruction");
        // Sparse block bitmaps also support constant-time queries for exposed voxel faces.
        const int by=(extent[1]+7)/8,bz=(extent[2]+7)/8;
        std::vector<int> lookup(((extent[0]+7)/8)*by*bz,-1);
        std::vector<std::array<uint64_t,8>> blocks;
        auto blockindex=[&](int x,int y,int z){return ((x/8)*by+y/8)*bz+z/8;};
        for(auto &a:cells){
            int &b=lookup[blockindex(a[0],a[1],a[2])];
            if(b<0){b=int(blocks.size());blocks.emplace_back(std::array<uint64_t,8>{});}
            blocks[b][a[0]&7]|=uint64_t(1)<<((a[1]&7)*8+(a[2]&7));
        }
        auto inside=[&](int x,int y,int z){
            if(x<0||y<0||z<0||x>=extent[0]||y>=extent[1]||z>=extent[2])return false;
            int b=lookup[blockindex(x,y,z)];
            return b>=0&&(blocks[b][x&7]&(uint64_t(1)<<((y&7)*8+(z&7))));
        };
        std::vector<Point> out;
        for(auto &a:cells){
            bool boundary=false;
            for(int k=0;k<6;k++)if(!inside(a[0]+DX[k],a[1]+DY[k],a[2]+DZ[k])){boundary=true;break;}
            if(!boundary)continue;
            out.push_back({float(lo[0]+(a[0]+.5)*pitch),float(lo[1]+(a[1]+.5)*pitch),
                           float(lo[2]+(a[2]+.5)*pitch),128,128,128});
        }
        for(auto& im:views){
            for(auto &p:out){
                auto q=im.view.project(p.x,p.y,p.z);
                if(q.z>0&&q.u>=0&&q.u<w&&q.v>=0&&q.v<h){
                    float &ref=im.depth[int(q.v)*w+int(q.u)];ref=std::min(ref,float(q.z));
                }
            }
        }
        for(auto &p:out){
            double best=1e20;
            for(auto& im:views){
                auto q=im.view.project(p.x,p.y,p.z);
                if(q.z<=0||q.u<0||q.u>=w||q.v<0||q.v>=h||q.z>=best) continue;
                int index=int(q.v)*w+int(q.u);auto c=im.rgb+index*3;
                if(q.z<=im.depth[index]+2*pitch && (c[0]||c[1]||c[2])){
                    p.r=c[0];p.g=c[1];p.b=c[2];best=q.z;
                }
            }
        }
        std::ofstream file(path,std::ios::binary);
        if(!file)throw std::runtime_error("Cannot create output");
        file<<"ply\nformat binary_little_endian 1.0\nelement vertex "<<out.size()
            <<"\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
        file.write(reinterpret_cast<const char*>(out.data()),out.size()*sizeof(Point));
        if(!file)throw std::runtime_error("Output failed");
        return int(out.size());
    } catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return -1;}
}
