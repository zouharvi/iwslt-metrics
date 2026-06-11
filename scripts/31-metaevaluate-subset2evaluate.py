# %%

import collections

import subset2evaluate.select_subset # type: ignore
import numpy as np

# TODO:
data_metrics_all = None
data_human = None

# select data where we have all models
# aggregate by doc_id
docs = collections.defaultdict(dict)
results_clusters_all = collections.defaultdict(list)
results_corrs_all = collections.defaultdict(list)
for langs in ["ende", "enzh"]:
    for line_metric, line_human in zip(data_metrics_all['COMETkiwi (text) baselines'][langs], data_human[langs]):
        docs[
            f"{line_human['audio_path']} {line_human['src_text_system']} {line_human['start_timestamp']}:{line_human['end_timestamp']}"
        ][line_human["tgt_system"]] = (line_human["score"], line_metric, line_human["tgt_text"])

    data_s2e = [
        {
            "scores": {sys: {"human": x, "metric": x_metric} for sys, (x, x_metric, text) in doc.items()},
            "tgt": {sys: text for sys, (x, x_metric, text) in doc.items()}
        }
        for doc in docs.values()
        if len(doc) == 8
    ]
    data_new = {
        "diversity_chrf": subset2evaluate.select_subset.basic(
            data_s2e, method="diversity", metric="chrf"
        ),
        "diversity_lm": subset2evaluate.select_subset.basic(
            data_s2e, method="diversity", metric="lm"
        ),
        "metric_var": subset2evaluate.select_subset.basic(
            data_s2e, method="metric_var", metric="metric"
        ),
        "metric_avg": subset2evaluate.select_subset.basic(
            data_s2e, method="metric_avg", metric="metric"
        ),
    }
    for seed in range(10):
        data_new["random" + str(seed)] = subset2evaluate.select_subset.basic(
            data_s2e, method="random", seed=seed
        )
    results_clusters = collections.defaultdict(list)
    results_corrs = collections.defaultdict(list)
    for subset_size in range(100, 800+1, 100):
        for method, data_new_method in data_new.items():
            results_clusters[method].append(subset2evaluate.evaluate.eval_subset_clusters(
                data_new_method[:subset_size], metric="human"
            ))
            results_corrs[method].append(subset2evaluate.evaluate.eval_subset_correlation(
                data_new_method[:subset_size], data_s2e, metric="human", correlation="kendall"
            ))

    for method in data_new.keys():
        results_clusters_all[method].append(results_clusters[method])
        results_corrs_all[method].append(results_corrs[method])

print("corr")
print({k: f"{np.mean(v):.3f}" for k, v in results_corrs_all.items()})
print("clusters")
print({k: f"{np.mean(v):.1f}" for k, v in results_clusters_all.items()})

# %%

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "serif"
plt.rcParams["lines.linewidth"] = 1.5

# nice colors that are not default
plt.rcParams["axes.prop_cycle"] = plt.cycler(color=[ # type: ignore
    "#FFAE00",  # Orange
    "#FF7300",  # Orange
    "#186C9D",  # Sky Blue
    "#5D189D",  # Sky Blue
])

results_corrs_flat = {
    method: np.mean(results_corrs_all[method], axis=0) for method in results_corrs_all.keys()
}
results_corrs_flat["random"] = np.mean([
    results_corrs_flat["random" + str(seed)] for seed in range(10)
], axis=0)
results_clusters_flat = {
    method: np.mean(results_clusters_all[method], axis=0) for method in results_clusters_all.keys()
}
results_clusters_flat["random"] = np.mean([
    results_clusters_flat["random" + str(seed)] for seed in range(10)
], axis=0)

fig, axs = plt.subplots(1, 2, figsize=(10, 3))

for method, method_v in results_corrs_flat.items():
    if method.startswith("random") and method != "random":
        continue
    axs[0].plot(
        method_v,
        color="black" if method == "random" else None,
        label=method.replace("_", " ").capitalize(),
    )

for method, method_v in results_clusters_flat.items():
    if method.startswith("random") and method != "random":
        continue
    axs[1].plot(
        method_v,
        color="black" if method == "random" else None,
        label=method.replace("_", " ").capitalize(),
    )

axs[0].set_ylim(0.7, 1.01)
axs[1].set_ylim(4, 7.01)
axs[0].set_ylabel("Kendall's tau ($\\tau_b$)")
axs[1].set_ylabel("Number of statistical clusters")

axs[0].set_xticks([0, 1, 2, 3, 4, 5, 6, 7], [100, 200, 300, 400, 500, 600, 700, 800])
axs[1].set_xticks([0, 1, 2, 3, 4, 5, 6, 7], [100, 200, 300, 400, 500, 600, 700, 800])
axs[0].set_xlabel("Subset size")
axs[1].set_xlabel("Subset size")

for ax in axs:
    ax.spines[["top", "right"]].set_visible(False)

axs[0].legend(
    framealpha=0,
    ncol=3,
    handlelength=1.5,
    handletextpad=0.3,
)
plt.tight_layout(pad=0)
plt.savefig("../figures/subset2evaluate.pdf")
plt.show()