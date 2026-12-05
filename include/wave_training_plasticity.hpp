#pragma once

#include "wave_trainer.hpp"
#include "wave_shortcuts.hpp"
#include <limits>

namespace ae::mind {

// Apply structural edits between sequences with exclusive access. Indices refer
// to the pre-edit edge vector. A successful commit resets runtime state.
class WaveTrainingPlasticity {
public:
    using Candidate = WaveShortcuts::Candidate;

    static void check_compatible(const WaveTrainer& trainer, const WaveNeuralCore& core) {
        WaveNeuralCore copy = core;
        trainer.apply_to(copy);
    }

    [[nodiscard]] static std::vector<Candidate> propose(
        const WaveTrainer& trainer, const WavePathActivity& activity,
        float frequency_threshold, float amplitude_threshold, std::size_t limit) {
        if (!std::isfinite(frequency_threshold) || frequency_threshold < 0 || frequency_threshold > 1 ||
            !std::isfinite(amplitude_threshold) || amplitude_threshold < 0 || amplitude_threshold > 1)
            throw std::invalid_argument("activity thresholds must be within [0,1]");
        std::vector<WaveShortcuts::Connection> snapshot;
        for (const auto& e : trainer.edges) {
            if (e.source >= trainer.coefficients.size() || e.destination >= trainer.coefficients.size() ||
                !std::isfinite(e.weight) || std::abs(e.weight) > 1)
                throw std::invalid_argument("invalid shortcut topology or weight");
            snapshot.push_back({e.source, e.destination, static_cast<float>(e.weight), e.feedback});
        }
        auto paths = WaveShortcuts::analyze(trainer.coefficients.size(), snapshot, 0,
                                             std::numeric_limits<std::size_t>::max(), true);
        std::vector<Candidate> result;
        for (auto path : paths) {
            const auto m = activity.measure(path.source, path.intermediate, path.destination);
            if (m.frequency == 0 || m.frequency < frequency_threshold || m.amplitude < amplitude_threshold) continue;
            path.weight = path.weight < 0 ? -0.03F : 0.03F;
            result.push_back(path);
        }
        std::sort(result.begin(), result.end(), [&](const Candidate& a, const Candidate& b) {
            const auto x = activity.measure(a.source, a.intermediate, a.destination);
            const auto y = activity.measure(b.source, b.intermediate, b.destination);
            if (x.frequency * x.amplitude != y.frequency * y.amplitude)
                return x.frequency * x.amplitude > y.frequency * y.amplitude;
            if (a.source != b.source) return a.source < b.source;
            if (a.destination != b.destination) return a.destination < b.destination;
            return a.intermediate < b.intermediate;
        });
        std::vector<Candidate> unique;
        for (const auto& c : result) {
            if (unique.size() == limit) break;
            if (std::none_of(unique.begin(), unique.end(), [&](const Candidate& p) {
                return p.source == c.source && p.destination == c.destination;
            })) unique.push_back(c);
        }
        return unique;
    }

    // max_outgoing counts both fixed and feedback edges, including existing ones.
    // Only proposals produced for the current topology should be supplied.
    static void apply(WaveTrainer& trainer, WaveNeuralCore& core,
                      const std::vector<Candidate>& additions,
                      const std::vector<std::size_t>& remove_indices,
                      std::size_t max_outgoing) {
        check_compatible(trainer, core);
        auto next = trainer.edges;
        std::vector<bool> remove(next.size(), false);
        for (auto i : remove_indices) {
            if (i >= next.size() || remove[i] || next[i].weight != 0.0)
                throw std::invalid_argument("only distinct exactly zero edges may be removed");
            remove[i] = true;
        }
        std::vector<WaveTrainer::Edge> updated;
        updated.reserve(next.size() - remove_indices.size() + additions.size());
        for (std::size_t i = 0; i < next.size(); ++i) if (!remove[i]) updated.push_back(next[i]);
        for (const auto& c : additions) {
            if (c.source >= trainer.coefficients.size() || c.destination >= trainer.coefficients.size() ||
                c.intermediate >= trainer.coefficients.size() || c.source == c.destination ||
                (c.weight != 0.03F && c.weight != -0.03F))
                throw std::invalid_argument("invalid shortcut");
            std::vector<WaveShortcuts::Connection> topology;
            for (const auto& e : updated)
                topology.push_back({e.source, e.destination, static_cast<float>(e.weight), e.feedback});
            const auto paths = WaveShortcuts::analyze(trainer.coefficients.size(), topology, 0,
                                                       std::numeric_limits<std::size_t>::max(), true);
            const bool valid_path = std::any_of(paths.begin(), paths.end(), [&](const Candidate& p) {
                return p.source == c.source && p.intermediate == c.intermediate &&
                       p.destination == c.destination && (p.weight < 0) == (c.weight < 0);
            });
            if (!valid_path) throw std::invalid_argument("invalid or cyclic shortcut path");
            std::size_t count = 0;
            bool first = false, second = false;
            for (const auto& e : updated) {
                if (e.source == c.source) {
                    ++count;
                    if (e.destination == c.destination) throw std::invalid_argument("shortcut already exists");
                    if (e.destination == c.intermediate && !e.feedback) first = true;
                }
                if (e.source == c.intermediate && e.destination == c.destination && !e.feedback) second = true;
            }
            if (!first || !second || count >= max_outgoing) throw std::invalid_argument("shortcut path or budget invalid");
            updated.push_back({c.source, c.destination, c.weight, false});
        }
        // Build a source-major runtime topology before committing either side.
        std::stable_sort(updated.begin(), updated.end(), [](const auto& a, const auto& b) { return a.source < b.source; });
        std::vector<std::vector<WaveNeuralCore::EdgeParameter>> runtime(trainer.coefficients.size());
        for (const auto& edge : updated)
            runtime[edge.source].push_back({static_cast<std::uint32_t>(edge.destination),
                                            static_cast<float>(edge.weight), edge.feedback});
        WaveNeuralCore candidate_core = core;
        candidate_core.replace_topology(runtime);
        WaveTrainer candidate_trainer = trainer;
        candidate_trainer.edges = std::move(updated);
        candidate_trainer.apply_to(candidate_core);
        core = std::move(candidate_core);
        trainer.edges.swap(candidate_trainer.edges);
    }
};
} // namespace ae::mind
