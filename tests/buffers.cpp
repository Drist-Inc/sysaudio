#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

#include <sysaudio/capture.hpp>
#include <sysaudio/mixer.hpp>
#include <sysaudio/primed_ring.hpp>

namespace {
    using namespace sysaudio;
    constexpr float kLsb = 1.0f / 32768;
    constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

    std::vector<int> count_from(int first, size_t size) {
        std::vector<int> items(size);
        std::iota(items.begin(), items.end(), first);
        return items;
    }

    template<typename T>
    std::vector<T> pop(PrimedRing<T>& ring, size_t count) {
        std::vector<T> out;
        ring.pop(count, [&out](std::span<const T> run) { out.insert(out.end(), run.begin(), run.end()); });
        return out;
    }

    void holds_back_until_primed_then_plays_in_order() {
        PrimedRing<int> ring(8, 8, 4);
        ring.push(count_from(1, 3));
        assert(pop(ring, 2).empty());
        assert(ring.size() == 3U);

        ring.push(count_from(4, 1));
        assert(pop(ring, 2) == (std::vector<int>{1, 2}));
        assert(pop(ring, 1) == (std::vector<int>{3}));
        assert(pop(ring, 1) == (std::vector<int>{4}));
        assert(ring.size() == 0U);
    }

    void running_dry_hands_out_the_rest_and_primes_again() {
        PrimedRing<int> ring(8, 8, 3);
        ring.push(count_from(1, 4));
        assert(pop(ring, 6) == (std::vector<int>{1, 2, 3, 4}));

        ring.push(count_from(5, 2));
        assert(pop(ring, 1).empty());
        ring.push(count_from(7, 1));
        assert(pop(ring, 3) == (std::vector<int>{5, 6, 7}));
    }

    void empty_pop_resets_priming() {
        PrimedRing<int> ring(4, 4, 2);
        ring.push(count_from(1, 2));
        assert(pop(ring, 2) == (std::vector<int>{1, 2}));
        assert(pop(ring, 1).empty());
        ring.push(count_from(3, 1));
        assert(pop(ring, 1).empty());
        ring.push(count_from(4, 1));
        assert(pop(ring, 1) == (std::vector<int>{3}));
    }

    void overflow_discards_oldest_to_trim_target() {
        PrimedRing<int> ring(5, 3, 1);
        assert(ring.push(count_from(1, 5)) == 0U);
        assert(ring.size() == 5U);
        assert(ring.push(count_from(6, 1)) == 3U);
        assert(ring.size() == 3U);
        assert(pop(ring, 5) == (std::vector<int>{4, 5, 6}));
    }

    void at_full_capacity_the_trim_keeps_the_newest() {
        PrimedRing<float> ring(4, 4, 1);
        ring.push(std::vector<float>{0.1f, 0.1f, 0.1f, 0.1f});
        assert(ring.push(std::vector<float>{0.2f, 0.2f}) == 2U);
        assert(pop(ring, 4) == (std::vector<float>{0.1f, 0.1f, 0.2f, 0.2f}));
    }

    void a_push_larger_than_the_capacity_keeps_its_newest() {
        PrimedRing<int> ring(4, 4, 1);
        ring.push(count_from(1, 2));
        assert(ring.push(count_from(3, 7)) == 5U);
        assert(pop(ring, 4) == (std::vector<int>{6, 7, 8, 9}));
    }

    void a_zero_trim_target_empties_the_ring() {
        PrimedRing<int> ring(1, 0, 1);
        ring.push(count_from(1, 1));
        assert(ring.push(count_from(2, 1)) == 2U);
        assert(ring.size() == 0U);
    }

    void wraps_around_the_end_in_order() {
        PrimedRing<int> ring(5, 5, 1);
        int next_in = 0;
        int next_out = 0;
        for (const size_t step : {3, 2, 4, 1, 5, 3, 3, 2}) {
            ring.push(count_from(next_in, step));
            next_in += static_cast<int>(step);
            const auto out = pop(ring, step);
            assert(out.size() == step);
            for (const int item : out) {
                assert(item == next_out++);
            }
        }
        assert(ring.size() == 0U);
    }

    void a_wrapped_pop_is_visited_in_two_runs() {
        PrimedRing<int> ring(4, 4, 1);
        ring.push(count_from(1, 3));
        assert(pop(ring, 3) == (std::vector<int>{1, 2, 3}));
        ring.push(count_from(4, 3));

        std::vector<std::vector<int>> runs;
        const size_t popped =
            ring.pop(3, [&runs](std::span<const int> run) { runs.emplace_back(run.begin(), run.end()); });
        assert(popped == 3U);
        assert(runs == (std::vector<std::vector<int>>{{4}, {5, 6}}));
    }

    void nothing_fits_in_no_capacity() {
        PrimedRing<int> ring(0, 0, 0);
        assert(ring.push(count_from(1, 3)) == 3U);
        assert(ring.size() == 0U);
        assert(pop(ring, 2).empty());
    }

    void emplace_writes_in_place_and_trims_like_push() {
        PrimedRing<int> ring(3, 2, 1);
        for (int i = 1; i <= 3; ++i) {
            assert(ring.emplace([i](int& slot) { slot = i; }) == 0U);
        }
        assert(ring.emplace([](int& slot) { slot = 4; }) == 2U);
        assert(ring.size() == 2U);
        assert(pop(ring, 3) == (std::vector<int>{3, 4}));

        PrimedRing<int> emptied(1, 0, 1);
        assert(emptied.emplace([](int& slot) { slot = 1; }) == 0U);
        bool written = false;
        assert(emptied.emplace([&written](int&) { written = true; }) == 2U);
        assert(!written);
        assert(emptied.size() == 0U);
    }

    std::vector<float> constant(size_t frames, float value) {
        return std::vector<float>(frames * kSystemAudioChannels, value);
    }

    std::vector<int16_t> pull(SystemAudioMixer& mixer, size_t frames) {
        std::vector<int16_t> out(frames * kSystemAudioChannels, -9);
        mixer.pull(out);
        return out;
    }

    void is_silent_without_sources() {
        SystemAudioMixer mixer(4, 16);
        for (const int16_t sample : pull(mixer, 8)) {
            assert(sample == 0);
        }
    }

    void sums_sources_and_clips_the_sum() {
        SystemAudioMixer mixer(1, 16);
        const auto quiet = constant(4, 0.25f);
        const auto loud = constant(4, 0.9f);
        mixer.push(1, quiet.data(), 4);
        mixer.push(2, quiet.data(), 4);
        mixer.push(3, loud.data(), 4);
        for (const int16_t sample : pull(mixer, 4)) {
            assert(sample == 32767);
        }

        mixer.remove(3);
        mixer.push(1, quiet.data(), 4);
        mixer.push(2, quiet.data(), 4);
        for (const int16_t sample : pull(mixer, 4)) {
            assert(sample == 16384);
        }
    }

    class Frames {
    public:
        void operator()(std::span<const int16_t> frame) { frames.emplace_back(frame.begin(), frame.end()); }

        std::vector<std::vector<int16_t>> frames;
    };

    void uneven_pushes_give_whole_frames() {
        constexpr size_t kChannels = sysaudio::kSystemAudioChannels;
        constexpr size_t kFrames = 3 * sysaudio::kFramesPer10ms;
        std::vector<float> samples(kFrames * kChannels);
        for (size_t i = 0; i < samples.size(); ++i) {
            samples[i] = static_cast<float>(i % 1'000) * kLsb;
        }

        SystemAudioFramer framer;
        Frames out;
        size_t offset = 0;
        for (const size_t frames : {1, 478, 1, 480, 7, 300, 173}) {
            framer.push(samples.data() + offset * kChannels, frames, kChannels, out);
            offset += frames;
        }
        assert(offset == kFrames);
        assert(out.frames.size() == 3u);
        for (size_t frame = 0; frame < out.frames.size(); ++frame) {
            assert(out.frames[frame].size() == SystemAudioFramer::kSamplesPerFrame);
            for (size_t i = 0; i < SystemAudioFramer::kSamplesPerFrame; ++i) {
                assert(out.frames[frame][i] ==
                       static_cast<int16_t>((frame * SystemAudioFramer::kSamplesPerFrame + i) % 1'000));
            }
        }
    }

    void holds_partial_frame_until_full() {
        const std::vector<float> samples(SystemAudioFramer::kSamplesPerFrame, 0.25f);
        SystemAudioFramer framer;
        Frames out;
        framer.push(samples.data(), sysaudio::kFramesPer10ms - 1, 2, out);
        assert(out.frames.empty());
        framer.push(samples.data(), 1, 2, out);
        assert(out.frames.size() == 1u);
        assert(out.frames[0] == std::vector<int16_t>(SystemAudioFramer::kSamplesPerFrame, 8192));
    }

    void scales_rounds_and_saturates() {
        std::vector<float> samples(SystemAudioFramer::kSamplesPerFrame, 0.0f);
        const std::vector<float> head{1.0f, -1.0f, 0.5f, -0.5f, 1.5f, -1.5f, 0.5f * kLsb, -0.5f * kLsb};
        std::ranges::copy(head, samples.begin());
        SystemAudioFramer framer;
        Frames out;
        framer.push(samples.data(), sysaudio::kFramesPer10ms, 2, out);
        assert(out.frames.size() == 1u);
        assert(std::vector<int16_t>(out.frames[0].begin(), out.frames[0].begin() + 8) ==
               (std::vector<int16_t>{32767, -32768, 16384, -16384, 32767, -32768, 1, -1}));
        assert(out.frames[0][8] == 0);
    }

    void rejects_wrong_channel_count_and_null_input() {
        const std::vector<float> mono(sysaudio::kFramesPer10ms * 2, 0.5f);
        SystemAudioFramer framer;
        Frames out;
        framer.push(mono.data(), mono.size(), 1, out);
        framer.push(mono.data(), sysaudio::kFramesPer10ms, 6, out);
        framer.push(nullptr, sysaudio::kFramesPer10ms, 2, out);
        assert(out.frames.empty());

        const std::vector<float> stereo(SystemAudioFramer::kSamplesPerFrame, -0.25f);
        framer.push(stereo.data(), sysaudio::kFramesPer10ms, 2, out);
        assert(out.frames.size() == 1u);
        assert(out.frames[0] == std::vector<int16_t>(SystemAudioFramer::kSamplesPerFrame, -8192));
    }

    void reset_drops_the_partial_frame() {
        const std::vector<float> before(SystemAudioFramer::kSamplesPerFrame, 0.5f);
        const std::vector<float> after(SystemAudioFramer::kSamplesPerFrame, -0.5f);
        SystemAudioFramer framer;
        Frames out;
        framer.push(before.data(), 100, 2, out);
        framer.reset();
        framer.push(after.data(), sysaudio::kFramesPer10ms, 2, out);
        assert(out.frames.size() == 1u);
        assert(out.frames[0] == std::vector<int16_t>(SystemAudioFramer::kSamplesPerFrame, -16384));
    }

    void interleaves_planar_samples_with_offset_and_stride() {
        const std::vector<float> left{0.0f, 0.25f, 0.5f, 1.0f};
        const std::vector<float> right{0.0f, -0.25f, -0.5f, kNan};
        const std::array<const float*, 2> channels{left.data(), right.data()};
        std::vector<int16_t> out(4);
        sysaudio::float_to_s16(channels, 1, 2, out);
        assert(out == (std::vector<int16_t>{16384, -16384, 32767, 0}));

        const std::vector<float> spaced_left{0.25f, 9.0f, 0.5f, 9.0f};
        const std::vector<float> spaced_right{-0.25f, 9.0f, -0.5f, 9.0f};
        const std::array<const float*, 2> spaced{spaced_left.data(), spaced_right.data()};
        sysaudio::float_to_s16(spaced, 2, 0, out);
        assert(out == (std::vector<int16_t>{8192, -8192, 16384, -16384}));
    }

    void per_channel_push_matches_the_interleaved_one() {
        std::vector<float> left(sysaudio::kFramesPer10ms * 2);
        std::vector<float> right(left.size());
        std::vector<float> interleaved(left.size() * 2);
        for (size_t i = 0; i < left.size(); ++i) {
            left[i] = static_cast<float>(i % 100) * kLsb;
            right[i] = -static_cast<float>(i % 70) * kLsb;
            interleaved[2 * i] = left[i];
            interleaved[2 * i + 1] = right[i];
        }
        SystemAudioFramer planar;
        SystemAudioFramer packed;
        Frames from_planar;
        Frames from_packed;
        const SystemAudioFramer::Channels channels{left.data(), right.data()};
        planar.push(channels, 1, 100, from_planar);
        const SystemAudioFramer::Channels rest{left.data() + 100, right.data() + 100};
        planar.push(rest, 1, left.size() - 100, from_planar);
        packed.push(interleaved.data(), left.size(), 2, from_packed);
        assert(from_planar.frames.size() == 2u);
        assert(from_planar.frames == from_packed.frames);
    }

    void silence_fills_across_frame_boundaries() {
        const std::vector<float> samples(SystemAudioFramer::kSamplesPerFrame, 0.5f);
        SystemAudioFramer framer;
        Frames out;
        framer.push(samples.data(), 100, 2, out);
        framer.push_silence(sysaudio::kFramesPer10ms, out);
        assert(out.frames.size() == 1u);
        assert(out.frames[0][199] == 16384);
        assert(out.frames[0][200] == 0);
        assert(out.frames[0].back() == 0);
        framer.push_silence(sysaudio::kFramesPer10ms - 100, out);
        assert(out.frames.size() == 2u);
        assert(out.frames[1] == std::vector<int16_t>(SystemAudioFramer::kSamplesPerFrame, 0));
    }

} // namespace

int main() {
    holds_back_until_primed_then_plays_in_order();
    running_dry_hands_out_the_rest_and_primes_again();
    empty_pop_resets_priming();
    overflow_discards_oldest_to_trim_target();
    at_full_capacity_the_trim_keeps_the_newest();
    a_push_larger_than_the_capacity_keeps_its_newest();
    a_zero_trim_target_empties_the_ring();
    wraps_around_the_end_in_order();
    a_wrapped_pop_is_visited_in_two_runs();
    nothing_fits_in_no_capacity();
    emplace_writes_in_place_and_trims_like_push();
    is_silent_without_sources();
    sums_sources_and_clips_the_sum();
    uneven_pushes_give_whole_frames();
    holds_partial_frame_until_full();
    scales_rounds_and_saturates();
    rejects_wrong_channel_count_and_null_input();
    reset_drops_the_partial_frame();
    interleaves_planar_samples_with_offset_and_stride();
    per_channel_push_matches_the_interleaved_one();
    silence_fills_across_frame_boundaries();
}
