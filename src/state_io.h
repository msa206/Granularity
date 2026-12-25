#pragma once
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

// The same layout is used in both directions. Never persist host pointers,
// bool representations, allocator state or unchecked buffer lengths.
class StateIO {
public:
    const bool reading;
    explicit StateIO(bool load) : reading(load) {}
    virtual ~StateIO() = default;
    virtual void bytes(void* data, size_t size) = 0;
    static void require(bool valid) {
        if (!valid) throw std::runtime_error("This project contains invalid data. Try another copy.");
    }
    template<class T> void field(T& value) {
        static_assert(std::is_arithmetic_v<T> && !std::is_same_v<T,bool>);
        bytes(&value, sizeof(value));
    }
    void field(bool& value) {
        uint8_t flag=value;
        field(flag);
        require(flag<=1);
        if (reading) value=flag!=0;
    }
    template<class T> void range(T& value, T low, T high) {
        field(value);
        require(value>=low && value<=high);
    }
    template<class T> static void same(T value, T expected) {
        if (value!=expected) throw std::runtime_error("The saved simulation does not match this version of Granularity.");
    }
    template<class T> void expect(T expected) {
        T value=expected;
        field(value);
        same(value,expected);
    }
};
