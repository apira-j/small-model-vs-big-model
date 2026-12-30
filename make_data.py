"""Create synthetic job ads together with their correct answers.

We pick the facts first (skills, salary, contract, languages), then write a
messy ad around them. The label is therefore always known. No real ad is copied.

To keep the test honest, the test ads use page layouts, wordings and some
skills that never appear in the training ads.

    python make_data.py
"""
import argparse
import random

from common import write_jsonl

TRAIN_SKILLS = [
    "Python", "SQL", "Java", "JavaScript", "TypeScript", "React", "Node.js", "Docker",
    "Kubernetes", "AWS", "Azure", "Git", "Linux", "PostgreSQL", "MongoDB", "PyTorch",
    "TensorFlow", "scikit-learn", "Pandas", "Spark", "Airflow", "Power BI", "Tableau",
    "Excel", "FastAPI", "Django", "Terraform", "C++", "Kafka", "Hugging Face",
    "LangChain", "CI/CD", "REST API", "Angular", "PHP", "Figma", "SAP", "Jira",
]
# Never seen in training.
TEST_ONLY_SKILLS = ["Rust", "Snowflake", "dbt", "MLflow", "Vue.js", "Scala",
                    "Databricks", "Looker", "Spring Boot", "Elasticsearch", "GCP", "R"]
SHORT_FORMS = {"Kubernetes": "k8s", "JavaScript": "JS", "PostgreSQL": "Postgres",
               "scikit-learn": "sklearn", "TypeScript": "TS"}

COMPANIES = ["Novalia", "Brumeo", "Datarive", "Kelvane", "Orsia Group", "Papillon Tech",
             "Lumetra", "Ferrano", "Quintessa", "Velmont", "Arkiso", "Tamaris Lab"]
CITIES = ["Paris", "Lyon", "Nantes", "Lille", "Toulouse", "Bordeaux", "La Défense",
          "Montreuil", "Rennes", "remote", "Grenoble"]
TITLES = {
    "en": ["Data Analyst", "ML Engineer", "Backend Developer", "Data Engineer", "AI Engineer",
           "Full Stack Developer", "DevOps Engineer", "BI Consultant"],
    "fr": ["Data Analyst", "Ingénieur IA", "Développeur Backend", "Data Engineer",
           "Ingénieur Machine Learning", "Développeur Full Stack", "Ingénieur DevOps",
           "Consultant BI"],
}
LANGUAGES = {"English": "anglais", "French": "français", "German": "allemand",
             "Spanish": "espagnol", "Italian": "italien"}

CONTRACT_WORDS = {
    "train": {
        "en": {"permanent": ["permanent contract", "CDI", "permanent, full time"],
               "fixed-term": ["fixed-term contract, 12 months", "CDD 6 months"],
               "internship": ["internship, 6 months", "6-month internship"],
               "apprenticeship": ["apprenticeship, 12 months", "work-study contract"],
               "freelance": ["freelance", "contractor (freelance)"]},
        "fr": {"permanent": ["CDI", "CDI temps plein", "poste en CDI"],
               "fixed-term": ["CDD 6 mois", "CDD de 12 mois"],
               "internship": ["stage 6 mois", "stage de fin d'études"],
               "apprenticeship": ["alternance 12 mois", "contrat d'apprentissage"],
               "freelance": ["freelance", "mission freelance"]},
    },
    "test": {
        "en": {"permanent": ["open-ended contract (CDI)"], "fixed-term": ["CDD, 9 months, renewable"],
               "internship": ["end-of-studies internship"], "apprenticeship": ["alternance, 24 months"],
               "freelance": ["freelance mission, 3 months"]},
        "fr": {"permanent": ["contrat à durée indéterminée"], "fixed-term": ["contrat à durée déterminée, 9 mois"],
               "internship": ["stage conventionné"], "apprenticeship": ["contrat en alternance (24 mois)"],
               "freelance": ["prestation en freelance"]},
    },
}

# Lines that hold no fact to extract. Some contain numbers or tool names on purpose.
NOISE = {
    "train": {
        "en": ["Meal vouchers worth 9€ per day.", "We are a team of 35 people.", "Founded in 2016.",
               "2 days of remote work per week.", "3 years of experience or more.",
               "No agencies please!!", "Dog friendly office :)", "Apply before the 15th.",
               "Our clients love us, 4.8/5 on review sites."],
        "fr": ["Tickets resto 9€/jour.", "Équipe de 35 personnes.", "Créée en 2016.",
               "2 jours de télétravail par semaine.", "3 ans d'expérience minimum.",
               "Cabinets s'abstenir !!", "Bonne ambiance :)", "Candidature avant le 15.",
               "Mutuelle prise en charge à 100%."],
    },
    "test": {
        "en": ["Transport pass refunded at 50%.", "Signing bonus of 1000€.", "We raised 12M€ last year.",
               "We moved away from Oracle two years ago.", "Ref: JOB-48213"],
        "fr": ["Navigo remboursé à 50%.", "Prime de cooptation de 1000€.", "Levée de fonds de 12M€.",
               "Nous avons quitté Oracle il y a deux ans.", "Réf : JOB-48213"],
    },
}

LANG_PHRASES = {
    "train": {"en": ["Languages: {l}", "You speak {l}", "Fluent {l} required"],
              "fr": ["Langues : {l}", "Vous parlez {l}", "{l} courant exigé"]},
    "test": {"en": ["Working proficiency in {l}", "{l} is a must"],
             "fr": ["Maîtrise professionnelle : {l}", "Niveau C1 en {l}"]},
}


def pick_salary(rng, contract):
    """Return (min, max, period). The numbers fit the kind of contract."""
    if rng.random() < 0.3:
        return None, None, None
    if contract == "internship":
        period = rng.choice(["month", "month", "hour"])
        low = rng.randrange(700, 1800, 50) if period == "month" else rng.choice([4.5, 5, 6, 7.5])
        step = 200 if period == "month" else 1
    elif contract == "apprenticeship":
        period, low, step = "month", rng.randrange(900, 1700, 50), 200
    elif contract == "freelance":
        period, low, step = "day", rng.randrange(300, 700, 25), 100
    else:
        period = rng.choice(["year", "year", "year", "month"])
        low = rng.randrange(30, 75) * 1000 if period == "year" else rng.randrange(2000, 4500, 100)
        step = rng.randrange(3, 12) * 1000 if period == "year" else 400
    shape = rng.choice(["range", "range", "single", "up_to", "from"])
    return {"range": (low, low + step, period), "single": (low, low, period),
            "up_to": (None, low, period), "from": (low, None, period)}[shape]


def number_text(rng, n, period, lang):
    if period == "year" and rng.random() < 0.6:
        return f"{n // 1000}" + rng.choice(["k", "K", "k€"])
    if isinstance(n, float):
        return (str(n).replace(".", ",") if lang == "fr" else str(n)) + "€"
    if n >= 1000:
        gap = rng.choice([" ", "", "." if lang == "fr" else ","])
        return f"{n // 1000}{gap}{n % 1000:03d}€"
    return f"{n}€"


def salary_text(rng, low, high, period, lang, split):
    per = {"en": {"year": ["per year", "gross/year"], "month": ["per month", "/month"],
                  "day": ["per day", "daily rate"], "hour": ["per hour", "/h"]},
           "fr": {"year": ["brut annuel", "par an"], "month": ["brut/mois", "par mois"],
                  "day": ["TJM", "par jour"], "hour": ["de l'heure", "/h"]}}[lang][period]
    p = rng.choice(per)
    if low is not None and high is not None and low != high:
        a, b = number_text(rng, low, period, lang), number_text(rng, high, period, lang)
        if split == "test":
            return f"{'between' if lang == 'en' else 'entre'} {a} {'and' if lang == 'en' else 'et'} {b} {p}"
        return f"{a}{rng.choice([' - ', '-', ' to ' if lang == 'en' else ' à '])}{b} {p}"
    if low is not None and high is not None:
        return f"{number_text(rng, low, period, lang)} {p}"
    if high is not None:
        word = {"train": {"en": "up to", "fr": "jusqu'à"}, "test": {"en": "max", "fr": "maximum"}}[split][lang]
        return f"{word} {number_text(rng, high, period, lang)} {p}"
    word = {"train": {"en": "from", "fr": "à partir de"}, "test": {"en": "starting at", "fr": "dès"}}[split][lang]
    return f"{word} {number_text(rng, low, period, lang)} {p}"


def layout_train(rng, f, lang):
    """Four layouts used for training and validation."""
    en = lang == "en"
    lines = {
        "skills": (f"Skills: {f['skills']}" if en else f"Compétences : {f['skills']}"),
        "salary": f["salary"] and (f"Salary: {f['salary']}" if en else f"Salaire : {f['salary']}"),
        "contract": f["contract"] and (f"Contract: {f['contract']}" if en else f"Contrat : {f['contract']}"),
        "lang": f["lang"],
        "noise": f["noise"],
    }
    kind = rng.randrange(4)
    if kind == 0:  # clean list, random order
        body = [v for v in lines.values() if v]
        rng.shuffle(body)
        return "\n".join([f"{f['title']} - {f['company']} - {f['city']}"] + body)
    if kind == 1:  # one paragraph
        intro = (f"{f['company']} is hiring a {f['title']} in {f['city']}." if en
                 else f"{f['company']} recrute un(e) {f['title']} à {f['city']}.")
        ask = f"You know {f['skills']}." if en else f"Vous maîtrisez {f['skills']}."
        return " ".join(x for x in [intro, f["noise"], ask, f["contract"] and f["contract"] + ".",
                                    f["salary"] and f["salary"] + ".", f["lang"] and f["lang"] + "."] if x)
    if kind == 2:  # bullets
        body = [v for v in lines.values() if v]
        rng.shuffle(body)
        head = f"*** {f['title'].upper()} *** {f['company']}, {f['city']}"
        return "\n".join([head] + [f"• {b}" for b in body])
    bits = [f["contract"], f["city"], f["salary"], f["skills"], f["lang"], f["noise"]]  # header line
    return f"{f['title']} (H/F)\n" + " | ".join(b for b in bits if b)


def layout_test(rng, f, lang):
    """Three layouts used only for the test set."""
    en = lang == "en"
    kind = rng.randrange(3)
    if kind == 0:  # chatty message
        out = [f"Hey! {f['company']} here, we need a {f['title'].lower()} ({f['city']})." if en
               else f"Hello ! Chez {f['company']} on cherche un profil {f['title'].lower()} ({f['city']})."]
        if f["salary"]:
            out.append(f"For the money: {f['salary']}." if en else f"Côté rému : {f['salary']}.")
        out.append(f["noise"])
        out.append(f"Day to day you'd touch {f['skills']}." if en else f"Au quotidien : {f['skills']}.")
        if f["contract"]:
            out.append(f"It's a {f['contract']}." if en else f"C'est un {f['contract']}.")
        if f["lang"]:
            out.append(f["lang"] + ".")
        return " ".join(out)
    if kind == 1:  # badly scraped page, line breaks lost
        out = ["Home > Jobs > " + f["title"], f["company"], "Save this job", f["salary"], f["contract"],
               f["city"], "What you bring" if en else "Votre profil", f["skills"], f["lang"], f["noise"],
               "Share | Report"]
        return "  ".join(x for x in out if x)
    out = [f"{'Role' if en else 'Poste'} / {f['title']}",  # email with facts at the end
           f["noise"],
           f"{'Stack' if en else 'Environnement technique'} -> {f['skills']}", f["lang"],
           "PS: " + ", ".join(x for x in [f["contract"], f["salary"]] if x) if (f["contract"] or f["salary"]) else None]
    return "\n\n".join(x for x in out if x)


def make_ad(rng, split):
    """Create one (ad, label) pair. split is 'train' or 'test'."""
    lang = rng.choice(["en", "fr"])
    if split == "train":
        skills = rng.sample(TRAIN_SKILLS, rng.randint(1, 7))
    else:  # about half the skills are new to the model
        skills = rng.sample(TEST_ONLY_SKILLS, rng.randint(1, 3)) + rng.sample(TRAIN_SKILLS, rng.randint(1, 3))
        rng.shuffle(skills)
    contract = rng.choice(["permanent", "permanent", "fixed-term", "internship", "apprenticeship", "freelance", None])
    low, high, period = pick_salary(rng, contract)
    langs = rng.sample(list(LANGUAGES), rng.choice([0, 1, 1, 2]))

    shown = [SHORT_FORMS[s] if s in SHORT_FORMS and rng.random() < 0.3 else s for s in skills]
    glue = rng.choice([", ", " / ", ", ", " + "])
    lang_line = None
    if langs:
        names = [x if lang == "en" else LANGUAGES[x] for x in langs]
        lang_line = rng.choice(LANG_PHRASES[split][lang]).format(l=(" and " if lang == "en" else " et ").join(names))
        lang_line = lang_line[0].upper() + lang_line[1:]
    facts = {
        "title": rng.choice(TITLES[lang]), "company": rng.choice(COMPANIES), "city": rng.choice(CITIES),
        "skills": glue.join(shown), "lang": lang_line,
        "contract": contract and rng.choice(CONTRACT_WORDS[split][lang][contract]),
        "salary": period and salary_text(rng, low, high, period, lang, split),
        "noise": rng.choice(NOISE[split][lang]),
    }
    ad = (layout_train if split == "train" else layout_test)(rng, facts, lang)
    if rng.random() < 0.15:
        ad = ad.lower()
    label = {"skills": skills, "salary_min": low, "salary_max": high, "salary_period": period,
             "contract": contract, "languages": langs}
    return ad, label


def make_split(n, split, seed, prefix):
    rng = random.Random(seed)
    rows, seen = [], set()
    while len(rows) < n:
        ad, label = make_ad(rng, split)
        if ad in seen:
            continue
        seen.add(ad)
        rows.append({"id": f"{prefix}-{len(rows):04d}", "source": "synthetic", "ad": ad, "label": label})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=1000)
    p.add_argument("--val", type=int, default=100)
    p.add_argument("--test", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    both = make_split(a.train + a.val, "train", a.seed, "train")
    write_jsonl("data/train.jsonl", both[:a.train])
    write_jsonl("data/val.jsonl", both[a.train:])
    write_jsonl("data/test.jsonl", make_split(a.test, "test", a.seed + 1, "test"))
    print(f"Wrote {a.train} train, {a.val} validation and {a.test} test ads to data/")


if __name__ == "__main__":
    main()
