#ifndef __VTK_BINARY_UTILS_H__
#define __VTK_BINARY_UTILS_H__

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <ostream>
#include <type_traits>

namespace bgk::utils {

template <typename T>
void write_vtk_binary(std::ostream &stream, const T &value) {
    static_assert(std::is_trivially_copyable_v<T>);
    static_assert(std::endian::native == std::endian::little || std::endian::native == std::endian::big);

    std::array<char, sizeof(T)> bytes{};
    std::memcpy(bytes.data(), &value, sizeof(T));

    if constexpr(std::endian::native == std::endian::little) {
        std::reverse(bytes.begin(), bytes.end());
    }

    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

} // namespace bgk::utils

#endif // __VTK_BINARY_UTILS_H__
