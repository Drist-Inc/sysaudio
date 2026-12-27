#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <sys/socket.h>
#include <sys/un.h>
#include <sysaudio/capture.hpp>
#include <sysaudio/device.hpp>
#include <unistd.h>

int main() {
    char dir[] = "/tmp/sysaudio-XXXXXX";
    assert(mkdtemp(dir));
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::snprintf(addr.sun_path, sizeof(addr.sun_path), "%s/pulse", dir);
    const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    assert(fd >= 0 && bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    assert(listen(fd, 1) == 0);
    assert(setenv("PULSE_SERVER", addr.sun_path, 1) == 0);
    auto capture = sysaudio::SystemAudioCapture::create();
    auto owner = std::make_shared<int>(0);
    auto start = std::chrono::steady_clock::now();
    assert(!capture->start(sysaudio::AudioCaptureScope::Everything, "", [owner](auto) {}));
    assert(owner.use_count() == 1);
    assert(std::chrono::steady_clock::now() - start >= std::chrono::seconds(2));

    auto engine = sysaudio::AudioDeviceEngine::create();
    auto dev_start = std::chrono::steady_clock::now();
    assert(engine->list_devices(sysaudio::AudioDirection::Output).empty());
    assert(std::chrono::steady_clock::now() - dev_start >= std::chrono::seconds(2));
    assert(!engine->output_running());
    assert(!engine->input_running());
    close(fd);
    unlink(addr.sun_path);
    rmdir(dir);
}
