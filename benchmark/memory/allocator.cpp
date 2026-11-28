#include "allocator.h"

#include <cstdlib>
#include <new>

long long live_bytes = 0;
long long peak_bytes = 0;
long long alloc_count = 0;

// delete is only given an address so each block carries its own size in a header in front of it
static const std::size_t header_size = 16;

void* operator new(std::size_t size) {
    char* block = static_cast<char*>(std::malloc(size + header_size));
    // the standard requires a replaced operator new to throw on failure
    if (block == nullptr) {
        throw std::bad_alloc();
    }
    // write the size into the header so delete can read it back later
    *reinterpret_cast<std::size_t*>(block) = size;

    live_bytes += static_cast<long long>(size);
    alloc_count++;
    if (live_bytes > peak_bytes) {
        peak_bytes = live_bytes;
    }

    return block + header_size;
}

void operator delete(void* p) noexcept {
    if (p == nullptr) {
        return;
    }
    char* block = static_cast<char*>(p) - header_size;
    live_bytes -= static_cast<long long>(*reinterpret_cast<std::size_t*>(block));
    // free the whole block
    std::free(block);
}

void* operator new[](std::size_t size) {
    return operator new(size);
}

void operator delete[](void* p) noexcept {
    operator delete(p);
}

void operator delete(void* p, std::size_t) noexcept {
    operator delete(p);
}

void operator delete[](void* p, std::size_t) noexcept {
    operator delete(p);
}

