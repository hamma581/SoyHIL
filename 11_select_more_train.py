"""STEP 4-1: pick MORE SLD images for annotation (TRAIN split only).

The first 553 images are already annotated. This picks new ones that
  * come from the TRAIN split only (val and test stay exactly as they are),
  * are ONE image per photo group, and never from a group already picked.
Output: <THESIS_ROOT>\\detection datasets\\SLD_to_annotate_2\\  (+ manifest2.csv)
    python 11_select_more_train.py                      (100 Caterpillar + 100 Diabrotica + 20 Healthy)
"""
import argparse, os, re, shutil
import pandas as pd
import config

SHORT = {"Caterpillar": "cat", "Diabrotica speciosa": "dia", "Healthy": "hea"}
USED = set("2,6,7,18,29,32,57,61,71,75,76,79,81,83,87,88,89,91,92,95,136,137,149,171,223,224,232,236,247,250,284,297,305,310,313,323,327,341,344,352,353,358,375,381,382,403,419,433,441,444,447,452,453,456,460,462,466,469,480,481,483,494,498,509,524,552,556,580,604,616,619,629,630,632,639,643,668,671,679,688,689,690,691,697,712,720,723,725,728,731,754,760,765,774,775,784,795,805,806,826,835,837,839,840,849,858,860,867,876,878,893,897,900,938,960,962,972,976,984,1030,1064,1094,1102,1110,1115,1120,1137,1145,1153,1157,1162,1165,1174,1182,1188,1205,1210,1213,1229,1235,1239,1245,1251,1252,1261,1423,1445,1667,1756,1823,1856,1901,2056,2145,2211,2301,2346,2379,2446,2457,2582,2607,2627,2629,2637,2638,2647,2648,2664,2665,2673,2674,2679,2683,2685,2692,2694,2703,2704,2716,2727,2732,2733,2736,2754,2757,2758,2773,2779,2793,2794,2802,2814,2822,2826,2831,2832,2836,2862,2863,2873,2876,2877,2899,2908,2916,2927,2935,2946,2948,2951,2957,2964,2968,2972,2988,3043,3052,3054,3068,3071,3076,3079,3092,3095,3101,3136,3140,3141,3163,3164,3170,3184,3191,3196,3201,3206,3207,3216,3220,3222,3223,3236,3241,3243,3249,3254,3261,3267,3292,3308,3312,3321,3322,3324,3328,3330,3336,3337,3342,3349,3355,3359,3361,3363,3364,3365,3366,3369,3376,3379,3380,3381,3382,3384,3386,3390,3402,3404,3410,3418,3420,3421,3423,3424,3428,3431,3438,3439,3451,3458,3466,3467,3474,3481,3483,3488,3498,3499,3506,3508,3514,3517,3519,3521,3541,3542,3548,3554,3560,3562,3564,3568,3577,3586,3596,3599,3632,3649,3650,3656,3657,3659,3665,3669,3671,3678,3689,3694,3695,3697,3698,3703,3705,3707,3708,3711,3713,3718,3724,3725,3728,3730,3733,3738,3925,3933,3935,3942,3955,3957,3960,3970,3971,3975,3980,3981,3984,3985,3992,3998,4000,4006,4007,4008,4014,4024,4036,4039,4041,4049,4052,4056,4058,4060,4067,4068,4070,4071,4072,4079,4084,4085,4086,4094,4104,4105,4108,4131,4144,4149,4168,4169,4170,4171,4172,4174,4178,4181,4188,4189,4191,4212,4224,4227,4231,4239,4242,4244,4247,4255,4257,4260,4262,4264,4267,4268,4269,4270,4271,4272,4273,4274,4275,4277,4286,4288,4291,4292,4299,4301,4304,4306,4311,4312,4314,4322,4327,4336,4338,4344,4349,4350,4353,4357,4359,4361,4363,4366,4368,4381,4385,4389,4390,4394,4401,4404,4413,4416,4425,4431,4434,4442,4443,4447,4448,4468,4475,4478,4480,4483,4485,4487,4492,4494,4496,4500,4506,4507,4511,4519,4529,4531,4539,4543,4551,4552,4553,4559,4576,4581,4598,4600,4601,4615,4616,4617,4618,4629,4634,4635,4636,5521,5524,5531,5537,5541,5544,5560,5571,5597,5620,5627,5628,5636,5639,5651,5658,5663,5675,5680,5685,5695,5697,6191,6201,6211,6215,6227,6228,6229,6231,6242,6250,6252,6264,6265,6272,6275,6276,6279,6298,6302,6330,6333,6339,6340,6344,6356,6359,6370,6378,6385".split(","))      # groups of the first 553 images


def main():
    config.go_to_project()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_per_class", type=int, default=100)
    ap.add_argument("--n_healthy", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    out = config.THESIS_ROOT / "detection datasets" / "SLD_to_annotate_2"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty. Delete it first for a new selection.")
    out.mkdir(parents=True, exist_ok=True)
    used = set(USED)
    old = config.THESIS_ROOT / "detection datasets" / "SLD_to_annotate" / "manifest.csv"
    if old.exists():                                         # also read the first manifest
        used |= {re.search(r"__g([^_]+)__", f).group(1) for f in pd.read_csv(old).file}
    df = pd.read_csv(config.SPLITS_DIR / "SLD_train.csv")
    one = df.groupby("group", as_index=False).first()
    one = one[~one.group.astype(str).isin(used)]
    rows = []
    for c, k in {"Caterpillar": a.n_per_class, "Diabrotica speciosa": a.n_per_class, "Healthy": a.n_healthy}.items():
        pool = one[one.label == c]
        pick = pool.sample(min(k, len(pool)), random_state=a.seed)
        for r in pick.itertuples():
            stem = re.sub(r"[^A-Za-z0-9]+", "_", os.path.splitext(os.path.basename(r.orig_path))[0])
            name = f"train__{SHORT[c]}__g{r.group}__{stem}{os.path.splitext(r.orig_path)[1].lower()}"
            shutil.copy2(r.orig_path, out / name)
            rows.append({"file": name, "split": "train", "class_folder": c, "orig_path": r.orig_path})
    man = pd.DataFrame(rows)
    man.to_csv(out / "manifest2.csv", index=False)
    print(man.groupby("class_folder").size())
    print(f"\n{len(man)} images copied to {out}  (groups already used and skipped: {len(used)})")


if __name__ == "__main__":
    main()
