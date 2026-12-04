// Linked to the exact patched llama core, not a second mmap implementation.
// Synthetic bytes only; Release builds use explicit checks, never assert().
#include "llama-mmap.h"
#include "korgis-expert-range-reader.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif
#include <unistd.h>
#include <vector>

static void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

struct temporary_file {
    std::string path;
    int fd = -1;
    explicit temporary_file(const char * root) : path(std::string(root) + "/korgis-file-only-XXXXXX") {
        fd = mkstemp(path.data());
        require(fd >= 0, "mkstemp failed");
    }
    ~temporary_file() {
        if (fd >= 0) close(fd);
        unlink(path.c_str());
    }
};

struct retained_fd {
    int value = -1;
    ~retained_fd() { if (value >= 0) close(value); }
};

static bool is_mapped(void * address, size_t page) {
#ifdef __APPLE__
    // Darwin mincore reports page state, not the existence of a VM region.
    // mach_vm_region returns the next region when the address lies in a hole.
    const auto target = reinterpret_cast<mach_vm_address_t>(address);
    mach_vm_address_t start = target;
    mach_vm_size_t size = 0;
    vm_region_basic_info_data_64_t info {};
    mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t object = MACH_PORT_NULL;
    const kern_return_t rc = mach_vm_region(mach_task_self(), &start, &size,
        VM_REGION_BASIC_INFO_64, reinterpret_cast<vm_region_info_t>(&info), &count, &object);
    if (object != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), object);
    if (rc == KERN_INVALID_ADDRESS) return false;
    require(rc == KERN_SUCCESS, "mach_vm_region failed");
    if (start > target) return false;
    require(target - start < size && page <= size - (target - start),
            "VM region does not contain complete page");
    return true;
#else
    unsigned char state = 0;
    errno = 0;
    const int rc = mincore(address, page, &state);
    if (rc == 0) return true;
    require(errno == ENOMEM, "unexpected mincore failure");
    return false;
#endif
}

int main(int argc, char ** argv) {
    try {
        require(argc == 2, "temporary root required");
        const long page_result = sysconf(_SC_PAGESIZE);
        require(page_result > 0, "page size unavailable");
        const size_t p = static_cast<size_t>(page_result);
        temporary_file tmp(argv[1]);
        require(ftruncate(tmp.fd, static_cast<off_t>(6*p)) == 0, "fixture truncate failed");
        for (size_t i = 0; i < 6; ++i) {
            const unsigned char value = static_cast<unsigned char>('A' + i);
            require(pwrite(tmp.fd, &value, 1, static_cast<off_t>(i*p)) == 1, "fixture write failed");
        }

        retained_fd shard;
        std::unique_ptr<llama_mmap> mapping;
        {
            llama_file source(tmp.path.c_str(), "rb");
            shard.value = fcntl(source.file_id(), F_DUPFD_CLOEXEC, 0);
            require(shard.value >= 0, "descriptor duplication failed");
            mapping = std::make_unique<llama_mmap>(&source, 0, false,
                                                   llama_mmap::ranges{{p+1, 5*p-1}});
        }
        // The model loader file is gone; both the mapping and retained FD survive.
        auto * base = static_cast<unsigned char *>(mapping->addr());
        require(base[p] == 'B' && base[4*p] == 'E', "fixture boundary mismatch");
        require(is_mapped(base+2*p, p) && is_mapped(base+3*p, p), "fixture mapping absent");
        mapping->unmap_fragment(p+1, 5*p-1, true);
        require(!is_mapped(base+2*p, p) && !is_mapped(base+3*p, p), "expert interiors remain mapped");
        require(is_mapped(base+p, p) && is_mapped(base+4*p, p), "shared boundary page lost");
        require(base[p] == 'B' && base[4*p] == 'E', "shared boundary payload changed");

        std::vector<unsigned char> staging(p);
        auto result = korgis::ssd::read_expert(&shard.value, 1, 0, p, 4*p, p, 1,
                                               staging.data(), staging.size());
        require(result.status == korgis::ssd::read_status::ok && result.bytes == p,
                "pread of unmapped expert failed");
        require(staging[0] == 'C' && staging[1] == 0, "expert bytes mismatch");
        mapping.reset();
        result = korgis::ssd::read_expert(&shard.value, 1, 0, p, 4*p, p, 2,
                                          staging.data(), staging.size());
        require(result.status == korgis::ssd::read_status::ok && staging[0] == 'D',
                "pread after mapping destruction failed");

        // Verify the exact ggml zero-sized host-weight buffer assumption used by
        // the candidate loader. Shape metadata survives without payload storage.
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({ggml_tensor_overhead()*2, nullptr, true}), &ggml_free);
        require(ctx != nullptr, "metadata context allocation failed");
        auto * weight = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, 32, 4, 8);
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
            ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 0),
            &ggml_backend_buffer_free);
        require(buffer != nullptr, "metadata buffer allocation failed");
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        weight->buffer = buffer.get();
        require(ggml_backend_buffer_is_host(buffer.get()), "metadata placement is not host");
        require(ggml_backend_buffer_get_size(buffer.get()) == 0 && weight->data == nullptr,
                "metadata-only tensor has payload");
        require(ggml_nbytes(weight) == 32*4*8*2 && weight->nb[2] == 32*4*2,
                "expert shape or stride changed");

        std::puts("PASS: strict mmap interiors, shared boundary pages, retained pread and metadata-only ggml buffer");
        return 0;
    } catch (const std::exception & exc) {
        std::fprintf(stderr, "FAIL: %s\n", exc.what());
        return 1;
    }
}
