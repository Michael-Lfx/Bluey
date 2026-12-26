#include "bluey/bluey.hpp"
#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
namespace {
template<class T> void put(std::vector<std::uint8_t>& b,T v) { const auto* p=reinterpret_cast<const std::uint8_t*>(&v); b.insert(b.end(),p,p+sizeof(T)); }
void str(std::vector<std::uint8_t>& b,const std::string& s) { put<std::uint64_t>(b,s.size()); b.insert(b.end(),s.begin(),s.end()); }
std::filesystem::path fixture() {
    std::vector<std::uint8_t> b;
    put<std::uint32_t>(b,0x46554747); put<std::uint32_t>(b,3); put<std::uint64_t>(b,1); put<std::uint64_t>(b,2);
    str(b,"general.architecture"); put<std::uint32_t>(b,8); str(b,"test");
    str(b,"general.alignment"); put<std::uint32_t>(b,4); put<std::uint32_t>(b,32);
    str(b,"test.weight"); put<std::uint32_t>(b,2); put<std::uint64_t>(b,4); put<std::uint64_t>(b,4); put<std::uint32_t>(b,0); put<std::uint64_t>(b,0);
    while(b.size()%32) b.push_back(0);
    for(int i=0;i<64;++i) b.push_back(static_cast<std::uint8_t>(i));
    auto p=std::filesystem::temp_directory_path()/"bluey_test.gguf";
    std::ofstream f(p,std::ios::binary); f.write(reinterpret_cast<const char*>(b.data()),static_cast<std::streamsize>(b.size()));
    return p;
}
}
int main() {
    const auto path=fixture();
    auto loaded=bluey::GgufLoader{}.load({path});
    assert(loaded.info.gguf_version==3);
    assert(loaded.info.architecture=="test");
    assert(loaded.info.tensors.size()==1);
    assert(loaded.info.tensors[0].name=="test.weight");
    assert(loaded.info.tensors[0].storage_bytes==64);
    assert(loaded.tensors->size()==1);
    auto view=loaded.tensors->view("test.weight");
    assert(view.valid());
    assert(view.bytes().size()==64);
    assert(std::to_integer<unsigned>(view.bytes()[63])==63);
    auto forged=loaded.info.tensors[0]; forged.absolute_offset=0;
    assert(!loaded.tensors->view(forged).valid());
    // A view owns the mmap independently of the LoadedModel object.
    loaded={};
    assert(view.bytes().size()==64);
    std::filesystem::remove(path);
    std::cout << "Bluey tests passed\n";
}
