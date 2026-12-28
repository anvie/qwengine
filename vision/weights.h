#pragma once
#include <nlohmann/json.hpp>
#include <cuda_bf16.h>
#include <fstream>
#include <filesystem>
#include <map>
#include <vector>
#include <iostream>
using B=__nv_bfloat16;
using Shape=std::vector<size_t>;
namespace fs=std::filesystem;
using std::string;
inline void check(bool ok,string msg){if(!ok)throw std::runtime_error(msg);}
inline void cu(cudaError_t e){check(e==cudaSuccess,cudaGetErrorString(e));}
struct Buffer {
 B* p=nullptr;
 explicit Buffer(size_t count){cu(cudaMalloc(&p,count*sizeof(B)));}
 ~Buffer(){cudaFree(p);}
 Buffer(const Buffer&)=delete;
 Buffer& operator=(const Buffer&)=delete;
};
struct Weights {
 std::map<string,Shape> expected;
 std::map<string,Buffer> data;
 size_t bytes=0;
 B* operator[](const string& k){return data.at(k).p;}
 explicit Weights(fs::path dir){
  auto pair=[&](string k,Shape shape){expected[k+".weight"]=shape;expected[k+".bias"]={shape[0]};};
  pair("patch_embed.proj",{1152,3,2,16,16});expected["pos_embed.weight"]={2304,1152};
  for(int i=0;i<27;i++){
   auto k="blocks."+std::to_string(i)+".";
   pair(k+"norm1",{1152});pair(k+"norm2",{1152});
   pair(k+"attn.qkv",{3456,1152});pair(k+"attn.proj",{1152,1152});
   pair(k+"mlp.linear_fc1",{4304,1152});pair(k+"mlp.linear_fc2",{1152,4304});
  }
  pair("merger.norm",{1152});pair("merger.linear_fc1",{4608,4608});pair("merger.linear_fc2",{2048,4608});
  const string prefix="model.visual.";
  for(auto& file:fs::directory_iterator(dir)){
   if(file.path().extension()!=".safetensors")continue;
   std::ifstream in(file.path(),std::ios::binary);uint64_t len=0;
   check(bool(in.read((char*)&len,8)) && len<=64*1024*1024,"invalid header");
   string hdr(len,' ');check(bool(in.read(hdr.data(),len)),"short header");
   auto j=nlohmann::json::parse(hdr);
   for(auto it=j.begin();it!=j.end();++it){
    if(it.key().find(prefix)!=0)continue;
    auto k=it.key().substr(prefix.size());auto& v=it.value();auto shape=expected.at(k);
    check(v.at("dtype")=="BF16" && v.at("shape").get<Shape>()==shape,"wrong format: "+k);
    size_t n=1;for(auto d:shape)n*=d;
    auto off=v.at("data_offsets").get<Shape>();auto size=file.file_size();
    check(off.size()==2 && off[0]<=off[1] && off[1]<=size-8-len && off[1]-off[0]==2*n,"invalid offset: "+k);
    check(data.try_emplace(k,n).second,"duplicate: "+k);
    std::vector<B> host(n);in.seekg(8+len+off[0]);check(bool(in.read((char*)host.data(),2*n)),"short read: "+k);
    cu(cudaMemcpy(data.at(k).p,host.data(),2*n,cudaMemcpyHostToDevice));bytes+=2*n;
   }
  }
  check(data.size()==expected.size(),"incomplete vision tower");
 }
};
