# %%

"""
Assume that submissions/ contains top-level directories corresponding to submission teams
"""

import itertools
import json
import random
import datasets
import glob
import csv
import tqdm
import collections

def load_submission_single(fname):
    fname_ende = f"{fname}/ende.txt"
    fname_enzh = f"{fname}/enzh.txt"
    with open(fname_ende, "r") as f:
        data_ende = [json.loads(x) if x != "\n" and x != "nan\n" else 0.0 for x in f]
    with open(fname_enzh, "r") as f:
        data_enzh = [json.loads(x) if x != "\n" and x != "nan\n" else 0.0 for x in f]

    return {"ende": data_ende, "enzh": data_enzh}


def load_submission_top(name):
    data_out = {}
    for metric_dir in sorted(glob.glob(f"../submissions/{name}/*")):
        metric_name = metric_dir.split("/")[-1]
        data_out[metric_name + " " + name] = load_submission_single(metric_dir)

    return data_out


MODEL_NAMES = {
    ("offline",     "HW-TSC"):   "model1",
    ("compression", "APG"):      "model2",
    ("compression", "KIT"):      "model3",
    ("compression", "TalTech"):  "model4",
    ("if_short",    "BSC"):      "model5",
    ("if_short",    "FBK"):      "model6",
    ("if_short",    "KIT"):      "model7",
    ("if_short",    "NLE"):      "model8",
    ("if_long",     "FBK"):      "model9",
    ("if_long",     "KIT"):      "model10",
    ("ref",         "ref"):      "model11",
}


def load_human():
    data = datasets.load_dataset("maikezu/iwslt2026-metrics-shared-test", split="test")
    data_ende = data.filter(lambda x: x["tgt_lang"] == "de").to_list() # type: ignore
    data_enzh = data.filter(lambda x: x["tgt_lang"] == "zh").to_list() # type: ignore

    data_map = collections.defaultdict(list)
    for line in itertools.chain(data_ende, data_enzh):
        line["scores"] = []
        data_map[("en-"+line["tgt_lang"], line["tgt_system"], line["tgt_text"])].append(line)
    

    # {'doc_id': '01_channel1', 'audio': None, 'audio_path': 'OFFLINE_TRACK1-CALLCENTER__audios/2026/apptek_call_center/test2026/audio/01_channel1_16kHz.wav', 'src_lang': 'en', 'tgt_lang': 'de', 'src_text': "Is that working now? And we're counting down.", 'src_text_system': 'whisper-large-v3', 'domain': 'apptek_call_center', 'start_timestamp': 1.24, 'end_timestamp': 3.04, 'tgt_system': 'model11', 'tgt_text': 'Ich arbeite in Kensington.'}

    # human.csv
    # {"package": "en-zh", "vendor": "A", "lp": "en-zh", "task": "if_long", "testset": "ACL", "user_id": 5549464, "system_id": "FBK", "segment_id": "en-zh.ACL.seg_0", "seg_id": "if_long.en-zh.ACL.FBK.seg_0", "score": 97}

    # human_segment_lookup.csv
    # [{"seg_id":"if_long.en-zh.ACL.KIT.seg_687","lp":"en-zh","testset":"ACL","task":"if_long","system":"if_long_KIT","doc_id":"HYQILrakKs","seg_idx_in_doc":8,"wav_file":"000103.wav","original_wav_name":"ACL_HYQILrakKs_seg_0687.wav","start":54.717,"end":63.342}]

    with open("../data/human.csv", "r") as f:
        reader = csv.DictReader(f)
        for line in tqdm.tqdm(list(reader)):
            if line["translation"] == "":
                continue

            subtask, langs, testset, system, _ = line["seg_id"].split(".")
            system = MODEL_NAMES[(subtask, system)]

            for line_out in data_map[(line["lp"], system, line["translation"])]:
                line_out["scores"].append(float(line["score"]))
    
    for line in itertools.chain(data_ende, data_enzh):
        random.shuffle(line["scores"])

    return {"ende": data_ende, "enzh": data_enzh}


data_human = load_human()

# %%

import statistics

def human_add_humanavg(data_human):
    for lang in ["ende", "enzh"]:
        for line in data_human[lang]:
            if len(line["scores"]) == 0:
                line["score"] = None
            else:
                line["score"] = statistics.mean(line["scores"])
    return data_human

def human_to_humanr(data_human, seed=0):
    r = random.Random(seed)
    data_out = {}
    for lang in ["ende", "enzh"]:
        data_out[lang] = []
        for line in data_human[lang]:
            if len(line["scores"]) == 0:
                data_out[lang].append(-1.0)
            else:
                data_out[lang].append(r.choice(line["scores"]))
    return data_out

human_add_humanavg(data_human)
data_human_r1 = human_to_humanr(data_human, seed=1)

# %%

data_metrics_all = (
    load_submission_top("Zarzu")
    | load_submission_top("TuAnh")
    | load_submission_top("Pranav")
    | load_submission_top("Tiecal")
    | load_submission_top("HydraQE")
    | load_submission_top("baselines")
    | {"human1": data_human_r1}
)

# check validity of dimensions
for name_metric, data_metric in data_metrics_all.items():
    print(name_metric)
    for lang in ["ende", "enzh"]:
        assert len(data_metric[lang]) == len(data_human[lang])
        # check is float
        assert all(type(x) is float for x in data_metric[lang])

        # take only non-None entries based on data_human
        data_metric[lang] = [x for x, y in zip(data_metric[lang], data_human[lang]) if y["score"] is not None]

# self take only non-None entries
data_human = {lang: [x for x in data_human[lang] if x["score"] is not None] for lang in ["ende", "enzh"]}


# %%
import collections
import scipy.stats
import numpy as np
import tqdm
import subset2evaluate.evaluate # type: ignore


def constant_aware_kendall(scores1, scores2):
    scores1 = np.array(scores1)
    scores2 = np.array(scores2)
    scores1constant = scores1.std() == 0
    scores2constant = scores2.std() == 0
    if scores1constant and scores2constant:
        return 1.0
    elif scores1constant or scores2constant:
        return 0.0
    out = scipy.stats.kendalltau(scores1, scores2, variant="b").correlation # type: ignore
    if np.isnan(out):
        return 0.0
    else:
        return out


def compute_segment_level(data_metric, data_human):
    # aggregate by doc_id
    docs = collections.defaultdict(list)
    for score_metric, line_human in zip(data_metric, data_human):
        docs[
            f"{line_human['audio_path']} {line_human['src_text_system']} {line_human['start_timestamp']}:{line_human['end_timestamp']}"
        ].append(
            {
                "score": line_human["score"],
                "score_pred": score_metric,
            }
        )

    corrs = [
        constant_aware_kendall(
            [line["score"] for line in doc],
            [line["score_pred"] for line in doc],
        )
        for doc in docs.values()
        if len(doc) >= 2
    ]
    return float(np.mean(corrs))


def compute_system_level(data_metric, data_human):
    # piggy-back on top of subset2evaluate's implementation which however needs some collation
    data_coll = collections.defaultdict(list)
    for score_metric, line_human in zip(data_metric, data_human):
        data_coll[
            f"{line_human['audio_path']} {line_human['src_text_system']} {line_human['start_timestamp']}:{line_human['end_timestamp']}"
        ].append(
            {
                "score": line_human["score"],
                "score_pred": score_metric,
                "tgt_system": line_human["tgt_system"],
            }
        )
    data_coll = [
        {
            "scores": {
                line["tgt_system"]: {
                    "score": line["score"],
                    "score_pred": line["score_pred"],
                }
                for line in doc
            }
        }
        for doc in data_coll.values()
    ]
    # take rows that have all systems
    # systems that are everywhere
    systems = set.union(*[set(doc["scores"].keys()) for doc in data_coll])
    data_coll = [doc for doc in data_coll if set(doc["scores"].keys()) == systems]
    for doc in data_coll:
        doc["scores"] = {system: doc["scores"][system] for system in systems}
    return subset2evaluate.evaluate.eval_subset_spa(
        data_coll, data_coll, metric=("score", "score_pred")
    )


def compute_metaeval(data_metric, data_human):
    return {
        "seg": compute_segment_level(data_metric, data_human),
        "sys": compute_system_level(data_metric, data_human),
    }


def joint_subset_whisper(data_metric, data_human):
    return zip(
        *[
            (score_metric, line_human)
            for score_metric, line_human in zip(data_metric, data_human)
            if line_human["src_text_system"] == "whisper-large-v3"
        ],
    )


def joint_subset_acl_human(data_metric, data_human):
    return zip(
        *[
            (score_metric, line_human)
            for score_metric, line_human in zip(data_metric, data_human)
            if line_human["src_text_system"] == "human"
            and line_human["domain"] == "acl"
        ],
    )


def joint_subset_acl_whisper(data_metric, data_human):
    return zip(
        *[
            (score_metric, line_human)
            for score_metric, line_human in zip(data_metric, data_human)
            if line_human["src_text_system"] == "whisper-large-v3"
            and line_human["domain"] == "acl"
        ],
    )


def joint_subset_subdomain(data_metric, data_human, domain):
    return zip(
        *[
            (score_metric, line_human)
            for score_metric, line_human in zip(data_metric, data_human)
            if line_human["domain"] == domain
        ],
    )


results = collections.defaultdict(dict)
results_acl_human = collections.defaultdict(dict)
results_acl_whisper = collections.defaultdict(dict)
results_acl = collections.defaultdict(dict)
results_itv = collections.defaultdict(dict)
results_apptek = collections.defaultdict(dict)

for data_metric1_name, data_metric1 in tqdm.tqdm(list(data_metrics_all.items())):
    for lang in ["ende", "enzh"]:
        results[data_metric1_name][lang] = compute_metaeval(
            *joint_subset_whisper(data_metric1[lang], data_human[lang])
        )
        results_acl_human[data_metric1_name][lang] = compute_metaeval(
            *joint_subset_acl_human(data_metric1[lang], data_human[lang])
        )
        results_acl_whisper[data_metric1_name][lang] = compute_metaeval(
            *joint_subset_acl_whisper(data_metric1[lang], data_human[lang])
        )
        results_acl[data_metric1_name][lang] = compute_metaeval(
            *joint_subset_subdomain(data_metric1[lang], data_human[lang], "acl")
        )
        results_itv[data_metric1_name][lang] = compute_metaeval(
            *joint_subset_subdomain(data_metric1[lang], data_human[lang], "itv")
        )
        results_apptek[data_metric1_name][lang] = compute_metaeval(
            *joint_subset_subdomain(data_metric1[lang], data_human[lang], "apptek_call_center")
        )


# %%
import statistics
import functools


def format_cell(x, min_v, max_v):
    v = min(1, max((x - min_v) / (max_v - min_v), 0))
    return f"\\cellcolor{{PaleGreen3!{100 * v:.0f}}}{{ {x:6.1%} }}".replace("%", "\\%")

def rreplace(s, old, new, occurrence):
    li = s.rsplit(old, occurrence)
    return new.join(li)

format_cell_seg = functools.partial(format_cell, min_v=0.1, max_v=0.9)
format_cell_sys = functools.partial(format_cell, min_v=0.7, max_v=0.9)


def format_cell_nocolor(x):
    return f"{{ {x:6.1%} }}".replace("%", "\\%")


def get_citation(metric):
    metric = (
        metric.replace("Zarzu", r"{\tiny \citet{metrics-eth:2026}}")
        .replace("TuAnh", r"{\tiny \citet{dinh-niehues-2025-generative}}")
        # .replace("HydraQE", r"{\tiny \citet{metrics-osu:2026}}")
        .replace("baselines", r"{\tiny Organizers}")
        .replace("Pranav", r"{\tiny \citet{metrics-cisco:2026}}")
        .replace("Tiecal", r"{\tiny \citet{metrics-kyunghee:2026}}")
    )
    metric = rreplace(metric, "HydraQE", r"{\tiny \citet{metrics-osu:2026}}", 1)
    if "human1" in metric:
        return metric.replace("human1", "Random human annotator"), r"{\tiny Annotators}"
    elif "{" not in metric:
        return metric.replace("Organizers", ""), "Organizers"
    else:
        metric, citation = metric.split("{", 1)
        return metric, "{" + citation


def print_results(results):
    print(" " * 33, "SEG    SYS  |  SEGde    SEGzh    SYSde    SYSzh")
    prev_citation = None
    for metric, metric_results in results.items():
        if metric in {"human2", "human3", "human4"}:
            continue
        result_seg = statistics.mean(
            [lang_result["seg"] for lang_result in metric_results.values()]
        )
        result_sys = statistics.mean(
            [lang_result["sys"] for lang_result in metric_results.values()]
        )
        metric = metric.replace("_", " ")
        metric = rreplace(metric, "primary", r"$\blacktriangleleft$", 1)
        metric = metric.replace("main", r"$\blacktriangleleft$")

        metric, citation = get_citation(metric)
        if prev_citation != citation:
            print(citation, "\\\\")
            prev_citation = citation
        print(
            f"\\hspace{{0.5em}} {metric:>30} & {format_cell_seg(result_seg)} & {format_cell_sys(result_sys)}",
            end=" & ",
        )
        print(
            " & ".join(
                [
                    format_cell_nocolor(metric_results[lang]["seg"])
                    for lang in ["ende", "enzh"]
                ]
            ),
            end=" & ",
        )
        print(
            " & ".join(
                [
                    format_cell_nocolor(metric_results[lang]["sys"])
                    for lang in ["ende", "enzh"]
                ]
            ),
            end=" \\\\\n",
        )


print("all")
print_results(results)


# %%

print("ACL HUMAN")
print_results(results_acl_human)
print("ACL WHISPER")
print_results(results_acl_whisper)

# TODO: delta
results_acl_human_minus_whisper = {
    metric: {
        lang: {
            "seg": results_acl_human[metric][lang]["seg"] - results_acl_whisper[metric][lang]["seg"],
            "sys": results_acl_human[metric][lang]["sys"] - results_acl_whisper[metric][lang]["sys"],
        }
        for lang in ["ende", "enzh"]
    }
    for metric in results_acl_human.keys()
}
print("ACL HUMAN - ACL WHISPER")
print_results(results_acl_human_minus_whisper)

# %%

print("ACL")
print_results(results_acl)
print("ITV")
print_results(results_itv)
print("APPTEK")
print_results(results_apptek)