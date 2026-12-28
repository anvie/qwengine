#pragma once
#include "weights.h"
struct Image {
 int h=0,w=0;
 std::vector<B> patches;
 explicit Image(const char* file){std::ifstream f(file,std::ios::binary); read(f);}
 explicit Image(std::istream& f){read(f);}
 void read(std::istream& f){
  f.read((char*)&h,4);f.read((char*)&w,4);
  check(f && h>=2 && w>=2 && h<=2048 && w<=2048 && !(h%2 || w%2) && h*w<=4096 && h*w>=256,"invalid grid");
  std::vector<unsigned char> pixels(h*w*768);
  check(bool(f.read((char*)pixels.data(),pixels.size())) && f.peek()==EOF,"invalid pixel length");
  patches.reserve(h*w*1536);
  for(int y=0;y<h;y+=2)for(int x=0;x<w;x+=2)
   for(int dy=0;dy<2;dy++)for(int dx=0;dx<2;dx++)
    for(int c=0;c<3;c++)for(int t=0;t<2;t++)
     for(int i=0;i<16;i++)for(int j=0;j<16;j++){
      int idx=((16*(y+dy)+i)*16*w+16*(x+dx)+j)*3+c;
      patches.push_back(__float2bfloat16(pixels[idx]/127.5f-1.f));
     }
 }
};
