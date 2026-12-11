// Double-double fallback for near-cancelling homology projections.
// Error-free sum and FMA product, with exponent-separated Pfaffian products.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
struct DD {double a,b; DD(double x=0., double y=0.) : a(x),b(y){}};
DD renorm(double a,double b){const double s=a+b;return {s,b-(s-a)};}
DD plus(DD a,DD b){
    const double s=a.a+b.a,v=s-a.a;
    return renorm(s,((a.a-(s-v))+(b.a-v))+(a.b+b.b));
}
DD minus(DD a,DD b){return plus(a,{-b.a,-b.b});}
DD mul(DD a,DD b){const double c=a.a*b.a;return renorm(c,std::fma(a.a,b.a,-c)+
    (a.a*b.b+a.b*b.a));}
DD divdd(DD a,DD b){const double q=a.a/b.a;const DD r=minus(a,mul(b,q));return renorm(q,r.a/b.a);}
DD scale(DD a,int e){return {std::ldexp(a.a,e),std::ldexp(a.b,e)};}
struct PF {DD mant;int exp;};
PF sector(int L,const unsigned char* errors,int species,DD small,DD big,int tx){
    const int n=4*L*L;std::vector<DD> mat(size_t(n)*n);
    std::vector<int> last(n,0),live(n+1),neighbors(n);
    std::vector<DD> v1(n),v2(n);
    auto leg=[L](int y,int x,int d){return 4*(L*(y==0?0:std::min(2*y-1,2*(L-y)))+x)+d;};
    auto put=[&](int i,int j, DD v) {
        if(i>j){std::swap(i,j);v={-v.a,-v.b};}
        mat[size_t(i)*n+j]=plus(mat[size_t(i)*n+j],v);
        last[i]=std::max(last[i],j);
    };
    for(int y=0;y<L;y++)for(int x=0;x<L;x++) {
        for(int d=0;d<4;d++)for(int f=d+1;f<4;f++) put(leg(y,x,d),leg(y,x,f),1.);
        int e=2*(y*L+x);
        int h=species ? e : 2*(y*L+(x+1)%L)+1;
        int v=species ? e+1 : 2*(((y+1)%L)*L+x);
        DD a=errors[h]?big:small,b=errors[v]?big:small;
        if(x==L-1 && tx)a={-a.a,-a.b};
        if(y!=L-1)b={-b.a,-b.b};
        put(leg(y,x,1),leg(y,(x+1)%L,3),a);
        put(leg(y,x,2),leg((y+1)%L,x,0),b);
    }
    for(int i=0;i<=n;i++)live[i]=i+1;
    PF pf={1.,0};
    for(int i=0;i<n;i=live[i]){
        DD* ri=&mat[size_t(i)*n];
        int j=live[i],prevj=i,par=0,pivpar=0;
        for(int prev=i,k=live[i];k<=last[i];prev=k,k=live[k],par^=1)
            if(std::abs(ri[k].a)>std::abs(ri[j].a)){j=k;prevj=prev;pivpar=par;}
        DD p=ri[j];if(p.a==0.)return {0.,0};
        DD f=mul(pf.mant,p);int e;std::frexp(f.a,&e);
        pf.mant=scale(f,-e);pf.exp+=e;
        if(pivpar)pf.mant={-pf.mant.a,-pf.mant.b};
        live[prevj]=live[j]; DD* rj=&mat[size_t(j)*n];
        int cnt=0;
        for(int k=live[i];k<=std::max(last[i],last[j]);k=live[k]) {
            DD v=k<j?mat[size_t(k)*n+j]:rj[k];
            if(k<j)v={-v.a,-v.b};
            if(ri[k].a || v.a) {neighbors[cnt]=k;v1[cnt]=ri[k];v2[cnt++]=v;}
        }
        for(int a=0;a<cnt;a++){
            const int k=neighbors[a]; DD* rk=&mat[size_t(k)*n];
            const DD u=divdd(v1[a],p),v=divdd(v2[a],p);
            last[k]=std::max(last[k],neighbors[cnt-1]);
            for(int b=a+1;b<cnt;b++){
                int l=neighbors[b];
                rk[l]=plus(rk[l],minus(mul(v,v1[b]),mul(u,v2[b])));
            }
        }
    }
    return pf;
}
}

extern "C" int precise_probability(int L,int species,double p,const unsigned char* b,double* logq){
    DD small=divdd(p,minus(1.,p)),big=divdd(1.,small);
    PF u=sector(L,b,species,small,big,0),v=sector(L,b,species,small,big,1);
    const int e=std::max(u.exp,v.exp);
    DD a=scale(u.mant,u.exp-e),c=scale(v.mant,v.exp-e),s=plus(a,c);
    if(s.a<=1e-25*(std::abs(a.a)+std::abs(c.a)))return 1;
    int k=0;
    for(int i=0;i<2*L*L;i++)k+=b[i];
    *logq=std::log(s.a)+(e-1)*std::log(2.)+k*std::log(p)+(2*L*L-k)*std::log1p(-p);
    return 0;
}
