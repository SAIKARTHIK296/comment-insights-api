import argparse
import csv
import random
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.constants import THEMES

TRAIN_BANK: dict[str, tuple[list[str], list[str], list[str]]] = {
    "waiting time": (
        ["Had to wait", "Kept waiting", "Stuck in queue", "Delayed for", "Waiting time was"],
        ["over 90 minutes", "almost two hours", "way too long", "nearly three hours", "over an hour"],
        ["outside OPD room", "at registration desk", "in the waiting lounge", "before token call", "at triage counter"],
    ),
    "staff behaviour": (
        ["Front desk employee", "Reception clerk", "Security guard", "Counter assistant", "Helpdesk staff"],
        ["spoke very rudely", "had an arrogant attitude", "shouted at patients", "ignored my questions", "acted hostile and impolite"],
        ["during check-in", "at the inquiry window", "while scrolling on phone", "in front of visitors", "with zero courtesy"],
    ),
    "doctor communication": (
        ["Consulting doctor", "Attending physician", "The specialist", "Senior consultant", "OPD doctor"],
        ["barely listened to symptoms", "rushed the checkup in two minutes", "never explained the diagnosis", "did not explain side effects", "dismissed my concerns"],
        ["during consultation", "without answering questions", "before giving prescription", "leaving me confused", "and hurried me out"],
    ),
    "clinical care": (
        ["Orthopedic surgeon", "Surgical team", "Consulting physician", "Medical team", "Knee surgery"],
        ["made an error during my procedure", "missed the cause of my symptoms", "managed my treatment poorly", "caused complications during surgery", "chose an unsuitable treatment plan"],
        ["during my hospital stay", "after reviewing my test results", "during the operation", "throughout my treatment", "during my recovery"],
    ),
    "nursing care": (
        ["Night-shift nurses", "Ward nurse", "Duty nursing staff", "Bedside nurse", "Inpatient nursing team"],
        ["ignored the call bell repeatedly", "handled the IV cannula roughly", "forgot scheduled painkiller", "took ages to check empty drip", "did not respond to pain"],
        ["throughout the overnight stay", "in the surgical ward", "while chatting at station", "during shift handover", "causing discomfort"],
    ),
    "physiotherapy and rehabilitation": (
        ["Physiotherapist", "Rehabilitation team", "Post-operative physio session", "Physiotherapy department", "Recovery exercise plan"],
        ["cancelled my scheduled therapy sessions", "used painful exercises without adjusting the plan", "did not guide my mobility exercises", "started my rehabilitation late", "failed to monitor my recovery"],
        ["after my knee operation", "during my inpatient stay", "throughout the recovery period", "despite repeated requests", "after discharge"],
    ),
    "billing and insurance": (
        ["Discharge billing counter", "Insurance TPA desk", "Accounts department", "Final hospital invoice", "Cashier counter"],
        ["added unexplained hidden charges", "delayed cashless approval for hours", "overcharged for consumables", "billed twice for same visit", "refused itemized breakdown"],
        ["at discharge time", "after submitting all documents", "during claim settlement", "with zero transparency", "causing financial stress"],
    ),
    "cleanliness": (
        ["Inpatient washroom", "Private ward room", "OPD corridor", "Bed linen provided", "Waiting hall restroom"],
        ["was filthy and smelled terrible", "had visible blood stains and dust", "was never mopped all day", "had overflowing waste bins", "had cockroaches near sink"],
        ["even after informing housekeeping", "next to patient bed", "during visiting hours", "raising infection worries", "with foul odor"],
    ),
    "food": (
        ["Patient lunch tray", "Hospital cafeteria meal", "Inpatient breakfast", "Evening soup and tea", "Prescribed diet meal"],
        ["was served ice cold and bland", "tasted stale and oily", "arrived two hours late", "ignored diabetic diet rules", "was watery and inedible"],
        ["for recovering inpatient", "in the dining canteen", "despite nutritionist notes", "with poorly washed utensils", "so patient ate nothing"],
    ),
    "facilities and parking": (
        ["Basement parking area", "Waiting room AC", "Patient elevator bank", "Entrance wheelchair bay", "Seating lounge upstairs"],
        ["had zero parking spots and chaotic valet", "was broken leaving hall hot", "had only one lift working", "had no wheelchairs available", "had broken chairs and no water"],
        ["during morning rush", "near emergency entrance", "for elderly patients", "on the third floor", "needing urgent repair"],
    ),
    "appointments": (
        ["Online appointment portal", "Booking helpline", "Scheduled follow-up slot", "Hospital app reservation", "Tele-booking desk"],
        ["cancelled my visit without SMS", "charged fee without giving slot", "double-booked the exact same time", "never answered phone calls", "rescheduled to wrong specialist"],
        ["after traveling across town", "despite confirmed booking", "creating check-in confusion", "forcing next-week rebooking", "wasting my morning"],
    ),
    "reports and lab": (
        ["Blood test report", "Diagnostic laboratory", "MRI scan summary", "Sample collection desk", "Pathology department"],
        ["was delayed by two full days", "was not uploaded to portal", "lost my urine sample", "mixed up my scan results", "pricked arm multiple times clumsily"],
        ["past promised delivery time", "holding up doctor review", "after paying urgent charges", "with careless tracking", "requiring repeat visit"],
    ),
    "pharmacy": (
        ["In-house pharmacy", "Ground-floor medicine counter", "Dispensing pharmacist", "Hospital medical store", "Prescription pickup window"],
        ["was out of stock for tablets", "handed over wrong dosage strip", "had one slow dispensing window", "did not explain insulin usage", "gave near-expiry syrup"],
        ["right after OPD visit", "for cardiac medicines", "leaving crowded line", "at discharge pickup", "forcing outside chemist search"],
    ),
}

HELDOUT_BANK: dict[str, list[str]] = {
    "waiting time": [
        "Sat outside the clinic for 110 minutes past my scheduled token.",
        "Queue did not budge for almost two hours during morning check-in.",
        "Waited endlessly in the outpatient hall with zero queue updates.",
        "Turnaround delay at registration took more than 75 mins.",
    ],
    "staff behaviour": [
        "Registration receptionist rolled her eyes and spoke harshly to us.",
        "Gate security was rude and argued when we asked for directions.",
        "Front desk clerk snapped impatiently at an elderly visitor.",
        "Helpdesk representative showed a dismissive attitude all morning.",
    ],
    "doctor communication": [
        "Physician rushed my consultation and never explained the diagnosis.",
        "Specialist barely listened and brushed aside my medication questions.",
        "Doctor did not explain possible side effects of the new tablets.",
        "Consultant gave a confusing treatment summary and hurried me out.",
    ],
    "clinical care": [
        "The surgeon's treatment caused a serious complication during my operation.",
        "My symptoms worsened because the treatment plan did not address the cause.",
        "The medical team missed an important problem in my test results.",
        "The procedure was handled poorly and recovery became more difficult.",
    ],
    "nursing care": [
        "Pressed the bedside nurse call bell three times with no response.",
        "Ward nurse inserted the IV cannula roughly and left it bleeding.",
        "Night nursing team missed my scheduled midnight painkiller dose.",
        "Duty nurses ignored the empty saline drip until we called them.",
    ],
    "physiotherapy and rehabilitation": [
        "My rehabilitation sessions were repeatedly cancelled after surgery.",
        "The therapist continued painful exercises without changing the plan.",
        "No one guided me through mobility exercises after my operation.",
        "Physiotherapy started late and delayed my recovery routine.",
    ],
    "billing and insurance": [
        "Cashless insurance approval stalled our discharge for five hours.",
        "Final bill included unexplained charges and duplicate fees.",
        "Accounts clerk refused to explain the overpriced consumables invoice.",
        "TPA desk mishandled our policy paperwork and delayed settlement.",
    ],
    "cleanliness": [
        "Washroom near OPD was wet, smelly, and clearly uncleaned.",
        "Found stained bedsheets and dusty floors inside the private ward.",
        "Overflowing trash bins sat in the corridor all afternoon.",
        "Room floor stayed sticky and housekeeping never came to mop.",
    ],
    "food": [
        "Inpatient dinner tray arrived lukewarm and the soup tasted sour.",
        "Cafeteria served stale snacks and cold tea at high prices.",
        "Hospital kitchen sent sugary dessert to a diabetic patient.",
        "Breakfast delivery came ninety minutes late and was inedible.",
    ],
    "facilities and parking": [
        "Basement parking was packed and both lifts were out of service.",
        "Broken air conditioning made the waiting hall unbearable.",
        "No wheelchair was ready at the emergency gate for my father.",
        "Cramped waiting lounge had broken seating and empty water cooler.",
    ],
    "appointments": [
        "Booked a cardiology slot on the app yet reception lost my record.",
        "My follow-up appointment was cancelled without any SMS alert.",
        "Booking helpline rang nonstop and nobody answered to reschedule.",
        "Clinic overbooked the 10 AM appointment slot causing total chaos.",
    ],
    "reports and lab": [
        "Fasting blood report was still missing on the portal two days late.",
        "Pathology lab misplaced my sample and demanded a repeat draw.",
        "MRI report delivery was delayed and held up my review visit.",
        "Lab technician poked my vein three times during blood collection.",
    ],
    "pharmacy": [
        "Hospital pharmacy did not stock half of my prescribed tablets.",
        "Pharmacist handed over the wrong dosage strip at pickup.",
        "Single open pharmacy window created a massive medicine queue.",
        "Dispensing counter gave zero instructions on storing the insulin.",
    ],
}

POSITIVE_TRAIN_BANK: dict[str, list[str]] = {
    "waiting time": [
        "The waiting time was short and the queue moved quickly.",
        "I was seen on time with almost no waiting.",
        "There was no waiting and the consultation was quick.",
        "The OPD wait was brief and staff kept us updated.",
        "Registration and triage were quick and organized.",
        "The consultation began at the scheduled time.",
        "We reached the doctor quickly after check-in.",
    ],
    "staff behaviour": [
        "Reception staff were courteous and helpful.",
        "The security guard kindly showed me the ward.",
        "Everyone at the help desk answered questions patiently.",
        "The front desk team treated us respectfully.",
        "The staff listened carefully and offered clear help.",
        "The receptionist was welcoming and polite.",
        "Reception staff were not rude and helped politely.",
    ],
    "doctor communication": [
        "The doctor listened carefully and explained my diagnosis clearly.",
        "The consultant answered all my questions patiently.",
        "The doctor explained treatment choices in simple language.",
        "The physician included my family in the discussion.",
        "The doctor explained the test results and next steps clearly.",
        "I felt heard during the consultation and understood the advice.",
    ],
    "clinical care": [
        "My surgeon performed the knee operation brilliantly and my recovery went smoothly.",
        "The treatment addressed my problem and my condition improved.",
        "The surgical team handled the procedure with great skill.",
        "My treatment plan worked well and recovery progressed as expected.",
    ],
    "nursing care": [
        "Nurses responded to the call bell promptly and checked on me regularly.",
        "The nursing staff handled my IV gently and explained each step.",
        "The bedside nurse was kind, attentive, and compassionate.",
        "Night nurses monitored my comfort throughout the stay.",
        "The nurses made sure I was comfortable and safe.",
        "The nurse checked my pain and helped me promptly.",
    ],
    "physiotherapy and rehabilitation": [
        "The physiotherapy team supported my recovery after surgery.",
        "My physiotherapist guided each exercise patiently.",
        "Rehabilitation sessions helped me regain strength and movement.",
        "The post-operative therapy team was supportive throughout recovery.",
    ],
    "billing and insurance": [
        "The billing statement was itemized and easy to understand.",
        "Insurance approval came quickly and staff explained the coverage.",
        "The cashier answered my questions clearly and promptly.",
        "Discharge charges were transparent with no surprises.",
        "The billing team processed the payment smoothly.",
        "The insurance desk kept us informed and handled the claim efficiently.",
    ],
    "cleanliness": [
        "The room and washroom were clean and smelled fresh.",
        "Housekeeping cleaned the room regularly.",
        "Fresh bedsheets were provided and the ward was hygienic.",
        "The corridors stayed spotless throughout our visit.",
        "The patient area was clean and well maintained.",
        "The washroom was tidy whenever I used it.",
    ],
    "food": [
        "The meals arrived warm and tasted fresh.",
        "Hospital food was tasty and matched the diet instructions.",
        "Breakfast came on time and was well prepared.",
        "The canteen served clean and satisfying food.",
        "The meal portions were good and the food was fresh.",
        "The diet meal was prepared carefully and tasted nice.",
    ],
    "facilities and parking": [
        "Parking was easy to find and the lift worked well.",
        "A wheelchair was ready at the entrance.",
        "The waiting area was comfortable and air conditioned.",
        "The facilities were accessible and well maintained.",
        "There was enough seating and the elevators were reliable.",
        "The hospital entrance and parking area were convenient.",
    ],
    "appointments": [
        "Booking online was easy and the appointment started on time.",
        "The helpline quickly found a convenient follow-up slot.",
        "Rescheduling was smooth and I received clear reminders.",
        "The clinic followed the appointment schedule.",
        "The appointment confirmation arrived quickly and was accurate.",
        "The booking process was simple and convenient.",
    ],
    "reports and lab": [
        "My report was ready on time and easy to view online.",
        "The lab staff collected the sample gently and explained the process.",
        "Test results were accurate and delivered promptly.",
        "The report was sent to my portal the same day.",
        "The lab team handled the tests carefully and efficiently.",
        "The report was clear and available before my review.",
    ],
    "pharmacy": [
        "The pharmacy had all the prescribed medicines in stock.",
        "The pharmacist explained when and how to take each medicine.",
        "My prescription was filled accurately and quickly.",
        "The medicine counter was organized and the queue was short.",
        "The pharmacist answered my questions patiently.",
        "The medicines were available and ready when I arrived.",
    ],
}

POSITIVE_HELDOUT: dict[str, list[str]] = {
    "waiting time": [
        "My token was called soon after I arrived at the clinic.",
        "The outpatient line moved steadily and we were seen promptly.",
        "There was very little delay before the consultation.",
        "The queue was short and the visit stayed on schedule.",
    ],
    "staff behaviour": [
        "The information desk employee gave directions with a smile.",
        "The hospital staff were considerate and spoke respectfully.",
        "A security officer patiently helped us locate the ward.",
        "The reception team welcomed us and answered every question.",
    ],
    "doctor communication": [
        "My specialist described the options and made sure I understood.",
        "The physician gave a clear explanation and listened to my concerns.",
        "The doctor discussed the results in a calm and understandable way.",
        "I received thoughtful answers during my consultation.",
    ],
    "clinical care": [
        "My orthopedic surgeon handled the procedure skillfully.",
        "The medical treatment improved my condition steadily.",
        "The surgical team managed the operation confidently.",
        "My recovery progressed well after the procedure.",
    ],
    "nursing care": [
        "The ward team checked my needs often and responded quickly.",
        "My nurse was gentle while changing the dressing.",
        "The nurses were attentive and reassuring during recovery.",
        "The bedside team responded quickly whenever I needed assistance.",
    ],
    "physiotherapy and rehabilitation": [
        "The rehabilitation staff encouraged me through my recovery exercises.",
        "My therapist showed me safe ways to regain movement.",
        "The therapy plan helped restore my strength after surgery.",
        "The post-surgery physiotherapy team supported my recovery.",
    ],
    "billing and insurance": [
        "The hospital explained each charge before I paid.",
        "The claim paperwork was completed without trouble.",
        "The final invoice was clear and matched the estimate.",
        "The insurance coordinator guided us through the approval steps.",
    ],
    "cleanliness": [
        "The ward was fresh, tidy, and comfortable.",
        "Housekeeping maintained a clean room during my stay.",
        "The wash area was spotless when I visited.",
        "The floors and patient bed were kept clean.",
    ],
    "food": [
        "My lunch was appetizing and served at the right temperature.",
        "The hospital meal was fresh and followed my prescribed diet.",
        "The cafeteria food was enjoyable and neatly served.",
        "The breakfast was tasty and arrived as scheduled.",
    ],
    "facilities and parking": [
        "The accessible entrance and elevators made moving around easy.",
        "We found parking without difficulty near the entrance.",
        "The waiting lounge had comfortable seating and working air conditioning.",
        "The hospital facilities were convenient for my family.",
    ],
    "appointments": [
        "I booked a follow-up easily and received a timely reminder.",
        "The clinic honored my appointment time.",
        "The booking desk quickly arranged a suitable consultation slot.",
        "Changing my appointment was straightforward.",
    ],
    "reports and lab": [
        "The diagnostic results appeared in the portal earlier than expected.",
        "The sample collection was smooth and the report was clear.",
        "The lab shared my results promptly with the doctor.",
        "My test report was accurate and ready for the follow-up.",
    ],
    "pharmacy": [
        "I collected every prescribed medicine in one quick visit.",
        "The pharmacy staff clarified the dosage before handing over the medicines.",
        "The medicine counter had the items I needed.",
        "The prescription was prepared correctly while I waited briefly.",
    ],
}

MIXED_SAME_THEME_TRAIN: tuple[tuple[str, str], ...] = (
    ("The nurses were gentle and supportive, but they left my call bell unanswered.", "nursing care"),
    ("The doctor listened to my concerns, but he rushed through the medication risks.", "doctor communication"),
    ("The receptionist was polite, but they sent us to the wrong ward.", "staff behaviour"),
    ("The first queue moved quickly, but later we waited over an hour.", "waiting time"),
    ("The room was clean, but housekeeping missed the washroom.", "cleanliness"),
    ("The meal was fresh, but it arrived much later than promised.", "food"),
    ("The insurance desk was helpful, but the final bill had unexplained charges.", "billing and insurance"),
    ("Booking was easy, but the clinic changed my slot without telling me.", "appointments"),
    ("The lab staff were careful, but my report was delayed.", "reports and lab"),
    ("The pharmacy had my medicine, but the queue took a long time.", "pharmacy"),
    ("The elevators worked well, but parking was difficult to find.", "facilities and parking"),
    ("The surgeon handled my knee operation skillfully, but the recovery treatment caused complications.", "clinical care"),
    ("The physiotherapist guided me well, but the exercises were not adjusted when I had pain.", "physiotherapy and rehabilitation"),
)

MIXED_SAME_THEME_HELDOUT: tuple[tuple[str, str], ...] = (
    ("My nurse checked on me kindly, but did not answer the call bell later.", "nursing care"),
    ("The physician explained the diagnosis, but skipped my questions about side effects.", "doctor communication"),
    ("The staff welcomed us, but one employee spoke harshly at discharge.", "staff behaviour"),
    ("We were called quickly at registration, but waited a long time for the doctor.", "waiting time"),
    ("The ward looked spotless, but the bathroom was not cleaned.", "cleanliness"),
    ("The food tasted good, but the dinner tray arrived cold.", "food"),
    ("The cashier explained the estimate, but the final invoice included extra fees.", "billing and insurance"),
    ("The appointment was confirmed, but the clinic cancelled it at the last minute.", "appointments"),
    ("The sample collection went smoothly, but the test result came late.", "reports and lab"),
    ("The pharmacist answered my questions, but my prescribed tablets were out of stock.", "pharmacy"),
    ("The waiting room was comfortable, but the wheelchair access was blocked.", "facilities and parking"),
    ("The surgical team managed my operation well, but my aftercare made recovery harder.", "clinical care"),
    ("The therapist supported my exercises, but the session plan caused unnecessary pain.", "physiotherapy and rehabilitation"),
)

NO_THEME_TRAIN = [
    "I visited the hospital this morning.",
    "My family came with me for the appointment.",
    "The hospital is near the main road.",
    "I arrived at the hospital after breakfast.",
    "This was my first visit to the clinic.",
    "We came to the hospital on Tuesday.",
]

NO_THEME_HELDOUT = [
    "I visited the clinic with a family member.",
    "This was my first hospital visit this year.",
    "We arrived at the hospital in the afternoon.",
    "The clinic is close to our neighborhood.",
]

NOISE = [("doctor", "dr"), ("hours", "hrs"), ("minutes", "mins"), ("reception", "recption"), ("pharmacy", "parmacist"), ("outpatient", "opd")]


def _add_noise(text: str, complaint: bool, rng: random.Random) -> str:
    if rng.random() > 0.18:
        return text
    out = text
    for old, new in NOISE:
        if old in out.lower() and rng.random() < 0.4:
            out = out.replace(old, new)
            break
    if rng.random() < 0.3:
        out += " " + (rng.choice(["😡", "👎"]) if complaint else rng.choice(["👍", "😊"]))
    return out


def generate_train(out_path: Path, seed: int) -> None:
    rng = random.Random(seed)
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    for theme in THEMES:
        openers, cores, places = TRAIN_BANK[theme]
        added = 0
        for _ in range(4000):
            if added >= 220:
                break
            tail = rng.choice(["", " yesterday", " this morning", " during our visit", " at the hospital"])
            text = _add_noise(f"{rng.choice(openers)} {rng.choice(cores)} {rng.choice(places)}{tail}.", True, rng)
            if text.lower() not in seen:
                seen.add(text.lower())
                rows.append((text, f"negative::{theme}"))
                added += 1
    pairs = [
        ("waiting time", "pharmacy"), ("waiting time", "billing and insurance"),
        ("staff behaviour", "billing and insurance"), ("waiting time", "appointments"),
        ("waiting time", "reports and lab"), ("cleanliness", "food"),
        ("cleanliness", "facilities and parking"), ("nursing care", "staff behaviour"),
        ("doctor communication", "waiting time"), ("pharmacy", "billing and insurance"),
        ("facilities and parking", "waiting time"),
    ]
    for t1, t2 in pairs:
        o1, c1, _ = TRAIN_BANK[t1]
        o2, c2, _ = TRAIN_BANK[t2]
        added = 0
        for _ in range(1000):
            if added >= 55:
                break
            text = _add_noise(f"{rng.choice(o1)} {rng.choice(c1)} and {rng.choice(o2).lower()} {rng.choice(c2)}.", True, rng)
            if text.lower() not in seen:
                seen.add(text.lower())
                rows.append((text, "|".join(sorted((f"negative::{t1}", f"negative::{t2}")))))
                added += 1
    prefixes = ["", "Overall, ", "Today, ", "Thankfully, ", "During our visit, ", "I appreciated that "]
    suffixes = ["", " throughout the visit", " during my stay", " which made a difference"]
    for theme in THEMES:
        added = 0
        for _ in range(6000):
            if added >= 140:
                break
            base = rng.choice(POSITIVE_TRAIN_BANK[theme]).rstrip(".")
            prefix = rng.choice(prefixes)
            body = base[0].lower() + base[1:] if prefix else base
            text = _add_noise(f"{prefix}{body}{rng.choice(suffixes)}.", False, rng)
            if text.lower() not in seen:
                seen.add(text.lower())
                rows.append((text, f"positive::{theme}"))
                added += 1

    mixed_pairs = [
        ("nursing care", "waiting time"),
        ("doctor communication", "billing and insurance"),
        ("staff behaviour", "appointments"),
        ("cleanliness", "food"),
        ("pharmacy", "waiting time"),
    ]
    for positive_theme, negative_theme in mixed_pairs:
        openers, cores, places = TRAIN_BANK[negative_theme]
        added = 0
        for _ in range(1000):
            if added >= 35:
                break
            praise = rng.choice(POSITIVE_TRAIN_BANK[positive_theme]).rstrip(".")
            complaint = f"{rng.choice(openers)} {rng.choice(cores)} {rng.choice(places)}"
            text = f"{praise}, but {complaint[0].lower()}{complaint[1:]}."
            if text.lower() not in seen:
                seen.add(text.lower())
                labels = sorted((f"positive::{positive_theme}", f"negative::{negative_theme}"))
                rows.append((text, "|".join(labels)))
                added += 1

    for text, theme in MIXED_SAME_THEME_TRAIN:
        labels = sorted((f"positive::{theme}", f"negative::{theme}"))
        rows.append((text, "|".join(labels)))

    added_neutral = 0
    for _ in range(1000):
        if added_neutral >= 100:
            break
        text = rng.choice(NO_THEME_TRAIN)
        if text.lower() not in seen:
            seen.add(text.lower())
            rows.append((text, ""))
            added_neutral += 1
    rng.shuffle(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "text", "themes"])
        for i, (txt, lbl) in enumerate(rows, 1):
            w.writerow([f"TR{i:04d}", txt, lbl])
    print(f"Generated {len(rows)} train rows -> {out_path}")


def generate_heldout(out_path: Path, seed: int) -> None:
    rng = random.Random(seed)
    rows: list[tuple[str, str]] = []
    suffixes = ["", " Yesterday.", " This morning.", " On Monday.", " Very frustrating.", " Needs fixing."]
    for theme in THEMES:
        for i in range(20):
            base = HELDOUT_BANK[theme][i % len(HELDOUT_BANK[theme])]
            suf = suffixes[(i // len(HELDOUT_BANK[theme])) % len(suffixes)]
            rows.append((f"{base}{suf}", f"negative::{theme}"))
    for theme in THEMES:
        for i in range(12):
            base = POSITIVE_HELDOUT[theme][i % len(POSITIVE_HELDOUT[theme])]
            suf = suffixes[(i // len(POSITIVE_HELDOUT[theme])) % len(suffixes)]
            rows.append((f"{base}{suf}", f"positive::{theme}"))
    for text, theme in MIXED_SAME_THEME_HELDOUT:
        labels = sorted((f"positive::{theme}", f"negative::{theme}"))
        rows.append((text, "|".join(labels)))
    for i in range(50):
        t1 = THEMES[i % len(THEMES)]
        t2 = THEMES[(i + 3) % len(THEMES)]
        if i % 2 == 0:
            positive_theme = THEMES[(i + 5) % len(THEMES)]
            praise = POSITIVE_HELDOUT[positive_theme][(i // 2) % len(POSITIVE_HELDOUT[positive_theme])].rstrip(".")
            comp = HELDOUT_BANK[t1][i % len(HELDOUT_BANK[t1])]
            labels = sorted((f"positive::{positive_theme}", f"negative::{t1}"))
            rows.append((f"{praise}, but {comp[0].lower()}{comp[1:]}", "|".join(labels)))
        else:
            c1 = HELDOUT_BANK[t1][i % len(HELDOUT_BANK[t1])].rstrip(".")
            c2 = HELDOUT_BANK[t2][i % len(HELDOUT_BANK[t2])]
            labels = sorted((f"negative::{t1}", f"negative::{t2}"))
            rows.append((f"{c1}, however {c2[0].lower()}{c2[1:]}", "|".join(labels)))
    for i in range(30):
        base = NO_THEME_HELDOUT[i % len(NO_THEME_HELDOUT)]
        suf = suffixes[(i // len(NO_THEME_HELDOUT)) % len(suffixes)]
        rows.append((f"{base}{suf}", ""))
    rng.shuffle(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "text", "themes"])
        for i, (txt, lbl) in enumerate(rows, 1):
            w.writerow([f"T{i:03d}", txt, lbl])
    print(f"Generated {len(rows)} heldout rows -> {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train", "heldout"], default="train")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.split == "train":
        generate_train(args.out or BASE_DIR / "data" / "generated_train" / "themes_sentiment_train.csv", args.seed)
    else:
        generate_heldout(args.out or BASE_DIR / "data" / "heldout" / "themes_sentiment_test.csv", args.seed + 100)
