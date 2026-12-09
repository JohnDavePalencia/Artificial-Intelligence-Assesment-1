# =====================================================================
#  RULE-BASED FOOD GROUP CLASSIFICATION  (research experiment code)
#  Paper: "Inferring Food Groups from Nutrient Profiles: A Comparison of
#  Two Rule-Based AI Algorithms"
#
#  Research question: how accurately can a rule-based AI infer the broad
#  food group of an item from portion-independent nutrient ratios, and can
#  a forward-chaining engine with certainty factors beat a simple ordered
#  rule list?
#
#  Algorithm A = ordered decision list (first matching rule wins)
#  Algorithm B = forward-chaining inference engine with certainty factors
#
#  Where each part of this file appears in the paper:
#    section 1  labels (keyword dictionary) ........... Section 3.1
#    section 2  data loading + 8 ratio features ........ Sections 3.1, 3.2
#               train/test split (seed 42) ............. Section 3.3
#    section 3  Algorithm A ............................ Section 3.4
#    section 4  Algorithm B ............................ Section 3.5
#    section 5  metrics, bootstrap CI, sign test ....... Section 3.6
#    section 6  cut-off sweep + ablation ............... Section 4.4
#    main()     prints every number used in Tables 1-4 and Figure 3
#
#  AI USE: Claude (Anthropic) helped me plan this experiment and write the
#  code (the rules, the metrics and the extra analysis in section 6). I ran
#  it, checked every number it prints against the tables in my paper, and
#  edited parts myself.
# =====================================================================
import re, glob, random, os
from math import comb
import pandas as pd

FOLDER = "FINAL FOOD DATASET"

def find_csvs():
    here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    for root in (FOLDER, here, os.getcwd(), "/kaggle/input"):
        if root and os.path.isdir(root):
            hits = sorted(glob.glob(os.path.join(root, "**", "FOOD-DATA-GROUP*.csv"), recursive=True))
            if hits:
                seen, files = set(), []
                for h in hits:                      # keep one copy of each file name
                    if os.path.basename(h) not in seen:
                        seen.add(os.path.basename(h)); files.append(h)
                return files
    return []

GROUPS = ["meat_fish", "dairy", "fruit", "vegetable", "grain", "sweet"]

#1. LABELS (ground truth comes from the food NAME only)
KW = {
 'meat_fish': r'\b(beef|pork|chicken|turkey|lamb|veal|salmon|tuna|cod|shrimp|crab|lobster|trout|haddock|bacon|ham|duck|goose|venison|mackerel|sardine|herring|tilapia|catfish|oyster|clam)\b',
 'dairy': r'\b(milk|cheese|yogurt|yoghurt|cream|whey|kefir)\b',
 'fruit': r'\b(apple|apples|banana|orange|grape|grapes|pear|peach|plum|cherry|cherries|strawberry|strawberries|blueberry|blueberries|raspberry|raspberries|mango|melon|cantaloupe|kiwi|pineapple|papaya|apricot|grapefruit|tangerine|watermelon|nectarine|fig|figs)\b',
 'vegetable': r'\b(broccoli|carrot|carrots|spinach|lettuce|cabbage|onion|onions|tomato|tomatoes|cucumber|celery|kale|cauliflower|asparagus|zucchini|squash|mushroom|mushrooms|pepper|peppers|beet|beets|radish|turnip|eggplant|artichoke|leek|okra|pumpkin)\b',
 'grain': r'\b(rice|bread|pasta|noodle|noodles|oat|oats|oatmeal|cereal|wheat|flour|barley|bagel|tortilla|couscous|rye|macaroni|spaghetti|cracker|crackers)\b',
 'sweet': r'\b(cake|cookie|cookies|candy|chocolate|pie|pudding|brownie|donut|doughnut|muffin|pastry|fudge|caramel|lollipop|marshmallow|frosting|icing|syrup|jelly|sorbet)\b',
}
# words that signal a mixed/ambiguous product, so we leave it out
EXCL = r'\b(juice|soup|sauce|salad|pizza|sandwich|burger|sandwiches|dish|casserole|stew|pot|dressing|roll|rolls|pickled|canned|dried|chips|with|and|in|flavored|flavoured|drink|beverage|baby|infant|substitute|imitation|powder|mix|peanut|cocoa|bouillon|soymilk|soy|almond|coconut|tea|nut|nuts|wafer|crust|tortellini|sugar|prickly|butter|oil|bologna|parfait|roughy|pancake|pancakes|croissant|lasagna|strudel|crisp|marmalade|topping|broth|biscuit|mcdonalds|kentucky|dunkin|asda|coffee|coffeecake|smoothie|sake|granola|box|dannon|oikos|slimfast)\b'

def label_name(name):
    name = name.lower()
    if re.search(EXCL, name):
        return None
    hits = [g for g, p in KW.items() if re.search(p, name)]
    return hits[0] if len(hits) == 1 else None     # exactly one group or skip

#2. LOAD + FEATURES (all ratios, so serving size cancels out)
def read_raw():
    files = find_csvs()
    if not files:
        raise SystemExit("No FOOD-DATA-GROUP*.csv files found. Set FOLDER at the top of this script "
                         "to the folder that contains FOOD-DATA-GROUP1.csv to GROUP5.csv "
                         "(on Kaggle: add the Food Nutrition Dataset to the notebook with 'Add data').")
    parts = [pd.read_csv(f) for f in files]
    parts = [p.loc[:, ~p.columns.str.contains("^Unnamed")] for p in parts]
    return files, parts

def load():
    files, parts = read_raw()
    a = pd.concat(parts, ignore_index=True)
    a["label"] = a["food"].map(label_name)
    d = a[a.label.notna() & (a["Caloric Value"] > 0)].copy().reset_index(drop=True)
    c = d["Caloric Value"]
    d["p_share"] = d.Protein * 4 / c            # share of energy from protein
    d["c_share"] = d.Carbohydrates * 4 / c      # share of energy from carbohydrate
    d["f_share"] = d.Fat * 9 / c                # share of energy from fat
    d["water_k"] = d.Water / c                  # g water per kcal
    d["fibre_k"] = d["Dietary Fiber"] / c * 100 # g fibre per 100 kcal
    d["sugar_r"] = (d.Sugars / d.Carbohydrates.where(d.Carbohydrates > 0)).fillna(0)
    d["ca_k"] = d.Calcium / c * 100             # mg calcium per 100 kcal
    d["vc_k"] = d["Vitamin C"] / c * 100        # mg vitamin C per 100 kcal
    return d

FEATURES = ["p_share", "c_share", "f_share", "water_k", "fibre_k", "sugar_r", "ca_k", "vc_k"]

def overview():
    """Dataset facts quoted in Section 1 and Section 3.1 of the paper."""
    files, parts = read_raw()
    a = pd.concat(parts, ignore_index=True)
    print(f"Files read: {len(files)} | foods: {len(a)} | columns: {a.shape[1]} | "
          f"missing values: {int(a.isna().sum().sum())} | duplicate rows: {int(a.duplicated().sum())}")
    print("Maximum Caloric Value per file:", [round(float(p['Caloric Value'].max())) for p in parts])
    print(f"Foods over 1,000 kcal: {int((a['Caloric Value'] > 1000).sum())}")
    for nm in ("banana cream pie", "peanut butter"):
        row = a[a.food.str.lower() == nm]
        if len(row):
            print(f"  '{nm}': {int(row['Caloric Value'].iloc[0])} kcal")

def split(d, seed=42, test_frac=0.4):
    test = d.groupby("label", group_keys=False).sample(frac=test_frac, random_state=seed)
    return d.drop(test.index).reset_index(drop=True), test.reset_index(drop=True)

#3. ALGORITHM A: ordered decision list
# Each rule is (name, condition, class). The FIRST rule that is true decides.
RULES_A = [
 ("A1 produce-fruit",  lambda r: r.water_k >= 0.8 and r.fibre_k >= 1.0 and r.p_share < 0.12, "fruit"),
 ("A2 produce-veg",    lambda r: r.water_k >= 0.8 and r.fibre_k >= 1.0,                     "vegetable"),
 ("A3 dairy",          lambda r: r.ca_k >= 80 and r.c_share < 0.4,                          "dairy"),
 ("A4 meat-fish",      lambda r: r.c_share < 0.25 and r.p_share >= 0.2,                     "meat_fish"),
 ("A5 sweet",          lambda r: (r.sugar_r >= 0.4 and r.f_share >= 0.1) or (r.c_share >= 0.4 and r.f_share >= 0.3), "sweet"),
 ("A6 grain",          lambda r: r.c_share >= 0.55 and r.sugar_r < 0.25,                    "grain"),
]
DEFAULT_A = "meat_fish"   # majority class, used if no rule fires

def predict_A(r):
    for name, cond, cls in RULES_A:
        if cond(r):
            return cls, name
    return DEFAULT_A, "default"

#4. ALGORITHM B: forward chaining + certainty factors
# Stage 1: base facts from the raw numbers.   Stage 2: facts derived from facts.
# Stage 3: group rules, each with a certainty factor (CF between 0 and 1).
BASE_FACTS = {
 "WATERY":        lambda r: r.water_k >= 0.8,
 "FIBRE_RICH":    lambda r: r.fibre_k >= 1.0,
 "PROTEIN_RICH":  lambda r: r.p_share >= 0.3,
 "LOW_PROTEIN":   lambda r: r.p_share < 0.12,
 "FAT_RICH":      lambda r: r.f_share >= 0.4,
 "CARB_DOMINANT": lambda r: r.c_share >= 0.55,
 "LOW_CARB":      lambda r: r.c_share < 0.25,
 "CALCIUM_RICH":  lambda r: r.ca_k >= 80,
 "SUGARY":        lambda r: r.sugar_r >= 0.4,
 "LOW_SUGAR":     lambda r: r.sugar_r < 0.25,
 "FATTY_CARB":    lambda r: r.c_share >= 0.4 and r.f_share >= 0.3,
 "HAS_VITC":      lambda r: r.vc_k >= 1.0,
}
DERIVED = [   # (needs all of these facts, then adds this fact)
 ({"WATERY", "FIBRE_RICH"},                 "PRODUCE"),
 ({"CARB_DOMINANT", "LOW_SUGAR"},           "STARCHY"),
 ({"LOW_CARB", "PROTEIN_RICH"},             "PROTEIN_FOOD"),
 ({"PRODUCE", "LOW_PROTEIN"},               "FRUITLIKE"),
 ({"PRODUCE", "HAS_VITC"},                  "FRESH_PRODUCE"),
]
GROUP_RULES = [  # (needs all facts, group, CF)
 ({"FRUITLIKE"},                            "fruit",     0.70),
 ({"FRUITLIKE", "SUGARY"},                  "fruit",     0.50),
 ({"PRODUCE"},                              "vegetable", 0.60),
 ({"PRODUCE", "HAS_VITC"},                  "vegetable", 0.30),
 ({"CALCIUM_RICH", "LOW_CARB"},             "dairy",     0.75),
 ({"CALCIUM_RICH", "FAT_RICH"},             "dairy",     0.30),
 ({"PROTEIN_FOOD"},                         "meat_fish", 0.70),
 ({"LOW_CARB", "FAT_RICH"},                 "meat_fish", 0.30),
 ({"SUGARY", "CARB_DOMINANT"},              "sweet",     0.45),
 ({"SUGARY", "FAT_RICH"},                   "sweet",     0.40),
 ({"FATTY_CARB"},                            "sweet",     0.45),
 ({"STARCHY"},                              "grain",     0.65),
 ({"STARCHY", "FIBRE_RICH"},                "grain",     0.20),
]
MIN_CF = 0.30   # below this the engine says "unknown" instead of guessing

def predict_B(r):
    facts = {f for f, cond in BASE_FACTS.items() if cond(r)}      # stage 1
    changed = True
    while changed:                                                # stage 2 (chaining)
        changed = False
        for needs, new in DERIVED:
            if needs <= facts and new not in facts:
                facts.add(new); changed = True
    cf = {}                                                       # stage 3
    fired = []
    for needs, grp, w in GROUP_RULES:
        if needs <= facts:
            cf[grp] = cf.get(grp, 0) + w * (1 - cf.get(grp, 0))   # MYCIN-style combination
            fired.append("+".join(sorted(needs)) + f"->{grp}({w})")
    if not cf:
        return "unknown", "no rule fired"
    best = max(cf, key=cf.get)
    if cf[best] < MIN_CF:
        return "unknown", "CF too low"
    return best, "; ".join(fired)

#5. METRICS
def metrics(true, pred):
    n = len(true)
    acc = sum(t == p for t, p in zip(true, pred)) / n
    per = {}
    for g in GROUPS:
        tp = sum(t == g and p == g for t, p in zip(true, pred))
        fp = sum(t != g and p == g for t, p in zip(true, pred))
        fn = sum(t == g and p != g for t, p in zip(true, pred))
        pr = tp / (tp + fp) if tp + fp else 0
        rc = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0
        per[g] = (pr, rc, f1)
    macro = sum(v[2] for v in per.values()) / len(GROUPS)
    cov = sum(p != "unknown" for p in pred) / n
    ans = [(t, p) for t, p in zip(true, pred) if p != "unknown"]
    acc_ans = sum(t == p for t, p in ans) / len(ans) if ans else 0
    return acc, macro, per, cov, acc_ans

def confusion(true, pred):
    cols = GROUPS + ["unknown"]
    m = pd.DataFrame(0, index=GROUPS, columns=cols)
    for t, p in zip(true, pred):
        m.loc[t, p] += 1
    return m

def bootstrap_ci(true, pred, fn, reps=2000, seed=1):
    rng = random.Random(seed); n = len(true); vals = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        vals.append(fn([true[i] for i in idx], [pred[i] for i in idx]))
    vals.sort()
    return vals[int(0.025 * reps)], vals[int(0.975 * reps)]

#6. EXTRA ANALYSIS: cut-off sensitivity and ablation of Algorithm B
from math import comb

def _flatten(fact):
    """Replace a derived fact by the base facts it is built from (removes the chaining stage)."""
    for needs, new in DERIVED:
        if new == fact:
            return set().union(*[_flatten(n) for n in needs])
    return {fact}

def _decide(cf):
    if not cf:
        return "unknown"
    best = max(cf, key=cf.get)
    return best if cf[best] >= MIN_CF else "unknown"

def _facts(r, chain=True):
    f = {k for k, c in BASE_FACTS.items() if c(r)}
    while chain:
        added = False
        for needs, new in DERIVED:
            if needs <= f and new not in f:
                f.add(new); added = True
        chain = added
    return f

def variant_no_chaining(r):
    f = _facts(r, chain=False); cf = {}
    for needs, g, w in GROUP_RULES:
        base = set().union(*[_flatten(n) for n in needs])
        if base <= f:
            cf[g] = cf.get(g, 0) + w * (1 - cf.get(g, 0))
    return _decide(cf), ""

def variant_strongest_rule(r):
    f = _facts(r); cf = {}
    for needs, g, w in GROUP_RULES:
        if needs <= f:
            cf[g] = max(cf.get(g, 0), w)
    return _decide(cf), ""

def variant_forced(r):
    p = predict_B(r)[0]
    return (p if p != "unknown" else DEFAULT_A), ""

def variant_hybrid(r):
    p = predict_B(r)[0]
    return (p if p != "unknown" else predict_A(r)[0]), ""

def sign_test(true, pred_a, pred_b):
    only_a = sum(a == t and b != t for t, a, b in zip(true, pred_a, pred_b))
    only_b = sum(a != t and b == t for t, a, b in zip(true, pred_a, pred_b))
    n, k = only_a + only_b, max(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else 1.0
    return only_a, only_b, p

def extras(te):
    global MIN_CF
    true = te.label.tolist()
    print("\n===== CUT-OFF SWEEP (Algorithm B, test set) =====")
    saved = MIN_CF
    for c in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        MIN_CF = c
        pred = [predict_B(r)[0] for r in te.itertuples()]
        acc, macro, per, cov, aa = metrics(true, pred)
        print(f"cut-off {c:.1f}: accuracy {acc:.3f} | macro-F1 {macro:.3f} | coverage {cov:.3f} | accuracy when answering {aa:.3f}")
    MIN_CF = saved
    print("\n===== ABLATION (test set) =====")
    pa = [predict_A(r)[0] for r in te.itertuples()]
    pb = [predict_B(r)[0] for r in te.itertuples()]
    variants = [("A: decision list", predict_A), ("B (full)", predict_B),
                ("B without chaining stage", variant_no_chaining),
                ("B strongest rule, no CF combination", variant_strongest_rule),
                ("B forced to answer", variant_forced),
                ("Hybrid: B, else A", variant_hybrid)]
    for name, fn in variants:
        pred = [fn(r)[0] for r in te.itertuples()]
        acc, macro, per, cov, aa = metrics(true, pred)
        line = f"{name:<38} accuracy {acc:.3f} | macro-F1 {macro:.3f} | coverage {cov:.3f} | answering {aa:.3f}"
        if name not in ("A: decision list",):
            oa, ob, p = sign_test(true, pa, pred)
            line += f" | vs A: A-only {oa}, variant-only {ob}, p={p:.3f}"
        if name not in ("A: decision list", "B (full)"):
            line += f" | predictions changed vs B: {sum(x != y for x, y in zip(pred, pb))}"
        print(line)

#7. RUN EVERYTHING
def main():
    print("===== DATASET (Sections 1 and 3.1) =====")
    overview()
    d = load(); tr, te = split(d)
    print(f"\nLabelled foods: {len(d)} (train {len(tr)}, test {len(te)})")
    print(d.label.value_counts().to_string(), "\n")
    print("===== TABLE 1: training-set median of each feature by group =====")
    print(tr.groupby("label")[FEATURES].median().round(2).loc[GROUPS].to_string(), "\n")
    for part, df in (("TRAIN", tr), ("TEST", te)):
        true = df.label.tolist()
        base = pd.Series(tr.label).mode()[0]
        print(f"===== {part} =====  majority baseline accuracy: {sum(t == base for t in true)/len(true):.3f}")
        for name, fn in (("A (decision list)", predict_A), ("B (forward chaining)", predict_B)):
            pred = [fn(r)[0] for r in df.itertuples()]
            acc, macro, per, cov, acc_ans = metrics(true, pred)
            print(f"\n{name}: accuracy {acc:.3f} | macro-F1 {macro:.3f} | coverage {cov:.3f} | accuracy when answering {acc_ans:.3f}")
            for g, (p, r_, f) in per.items():
                print(f"   {g:<10} P={p:.2f} R={r_:.2f} F1={f:.2f}")
            if part == "TEST":
                print(confusion(true, pred).to_string())
                lo, hi = bootstrap_ci(true, pred, lambda t, p: metrics(t, p)[0])
                lo2, hi2 = bootstrap_ci(true, pred, lambda t, p: metrics(t, p)[1])
                print(f"   95% bootstrap CI accuracy [{lo:.3f}, {hi:.3f}], macro-F1 [{lo2:.3f}, {hi2:.3f}]")
        if part == "TEST":
            pa = [predict_A(r)[0] for r in df.itertuples()]
            pb = [predict_B(r)[0] for r in df.itertuples()]
            oa, ob, p = sign_test(true, pa, pb)
            print(f"\nA vs B (exact sign test): A-only correct {oa}, B-only correct {ob}, p = {p:.3f}")
        print()
    extras(te)

if __name__ == "__main__":
    main()
