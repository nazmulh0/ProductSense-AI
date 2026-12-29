"""Fictional electronics catalogue authored for the public demo, not Amazon-PQA."""
from __future__ import annotations

import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from productsense.classify import vectorizer
from productsense.retrieval import AnswerRetriever, fit_tfidf


# Demo values are invented. No product, customer review or source dataset is copied.
MONITORS = [
    ("M24", "Studio Monitor 24", 24, "1920 × 1080", 75, 2, True, False),
    ("M27", "Studio Monitor 27", 27, "2560 × 1440", 144, 2, False, True),
    ("M32", "Studio Monitor 32", 32, "3840 × 2160", 60, 1, True, True),
    ("M34", "Studio Ultrawide 34", 34, "3440 × 1440", 120, 2, False, False),
]
WATCHES = [
    ("W40", "Motion Watch 40", 40, 5, True, True, "magnetic cradle", "ম্যাগনেটিক চার্জার"),
    ("W42", "Motion Watch 42", 42, 8, True, False, "USB-C dock", "USB-C ডক"),
    ("W44", "Motion Watch 44", 44, 12, False, True, "magnetic cradle", "ম্যাগনেটিক চার্জার"),
    ("W46", "Motion Watch 46", 46, 10, True, True, "USB-C dock", "USB-C ডক"),
]


def monitor_questions(size, resolution, hz, ports, speakers, usb_c):
    return [
        ("ports", "yes_no", "Does this monitor have HDMI ports?", f"Yes, this monitor has {ports} HDMI port(s).",
         "এই মনিটরে কি HDMI পোর্ট আছে?", f"হ্যাঁ, এই মনিটরে {ports}টি HDMI পোর্ট আছে।"),
        ("size", "open_ended", "What is the screen size?", f"The screen size is {size} inches.",
         "স্ক্রিনের আকার কত?", f"স্ক্রিনের আকার {size} ইঞ্চি।"),
        ("resolution", "open_ended", "What is the display resolution?", f"The display resolution is {resolution} pixels.",
         "ডিসপ্লের রেজোলিউশন কত?", f"ডিসপ্লের রেজোলিউশন {resolution} পিক্সেল।"),
        ("refresh", "open_ended", "What is the refresh rate?", f"The refresh rate is {hz} Hz.",
         "রিফ্রেশ রেট কত?", f"রিফ্রেশ রেট {hz} Hz।"),
        ("speaker", "yes_no", "Does it have built-in speakers?", "Yes, built-in speakers are included." if speakers else "No, built-in speakers are not included.",
         "এতে কি বিল্ট-ইন স্পিকার আছে?", "হ্যাঁ, বিল্ট-ইন স্পিকার আছে।" if speakers else "না, বিল্ট-ইন স্পিকার নেই।"),
        ("usb", "yes_no", "Does the monitor support USB-C video?", "Yes, USB-C video input is supported." if usb_c else "No, USB-C video input is not supported.",
         "মনিটরটি কি USB-C ভিডিও সাপোর্ট করে?", "হ্যাঁ, USB-C ভিডিও ইনপুট সাপোর্ট করে।" if usb_c else "না, USB-C ভিডিও ইনপুট সাপোর্ট করে না।"),
    ]


def watch_questions(size, battery, gps, water, charger, charger_bn):
    return [
        ("battery", "open_ended", "What is the battery life?", f"The estimated battery life is {battery} days in typical use.",
         "ব্যাটারি লাইফ কত দিন?", f"সাধারণ ব্যবহারে আনুমানিক ব্যাটারি লাইফ {battery} দিন।"),
        ("gps", "yes_no", "Does this watch have GPS?", "Yes, the watch includes built-in GPS." if gps else "No, the watch does not include built-in GPS.",
         "এই ঘড়িতে কি GPS আছে?", "হ্যাঁ, ঘড়িতে বিল্ট-ইন GPS আছে।" if gps else "না, ঘড়িতে বিল্ট-ইন GPS নেই।"),
        ("water", "yes_no", "Is the watch water resistant?", "Yes, this demo watch is rated for light splashes, not swimming." if water else "No, this demo watch has no water-resistance rating.",
         "ঘড়িটি কি পানি প্রতিরোধী?", "হ্যাঁ, হালকা পানির ছিটা সহ্য করে, সাঁতারের জন্য নয়।" if water else "না, ঘড়িটির পানি প্রতিরোধের রেটিং নেই।"),
        ("size", "open_ended", "What is the watch case size?", f"The watch case size is {size} mm.",
         "ঘড়ির কেসের আকার কত?", f"ঘড়ির কেসের আকার {size} মিমি।"),
        ("charger", "open_ended", "What type of charger is included?", f"The included charger is a {charger}.",
         "কোন ধরনের চার্জার দেওয়া আছে?", f"চার্জার হিসেবে {charger_bn} দেওয়া আছে।"),
        ("phone", "yes_no", "Does the watch pair with Android phones?", "Yes, the watch pairs with Android phones using Bluetooth.",
         "ঘড়িটি কি Android ফোনের সাথে যুক্ত হয়?", "হ্যাঁ, Bluetooth দিয়ে Android ফোনের সাথে যুক্ত হয়।"),
    ]


def build_catalog():
    rows = []
    for category, definitions, create in [("monitors", MONITORS, monitor_questions), ("smartwatches", WATCHES, watch_questions)]:
        for code, name, *spec in definitions:
            product_id = f"DEMO-{code}"
            for feature, kind, q_en, a_en, q_bn, a_bn in create(*spec):
                pair = f"{product_id}-{feature}"
                for lang, question, answer in [("en", q_en, a_en), ("bn", q_bn, a_bn)]:
                    rows.append({"asin": product_id, "item_name": name, "category": category,
                                 "qid": pair, "pair_id": pair, "source_question_id": pair,
                                 "lang": lang, "question": question, "answer": answer,
                                 "question_type": kind, "split": "train",
                                 "translation_status": "authored_demo", "translation_origin": "authored_demo"})
    return pd.DataFrame(rows)


def build_demo():
    """Fit lightweight demo models at startup; these are not the research checkpoints."""
    frame = build_catalog()
    retriever = AnswerRetriever(frame, fit_tfidf(frame))
    classifier = make_pipeline(vectorizer(), LinearSVC(random_state=42))
    classifier.fit(frame["question"], frame["question_type"])
    return frame, retriever, classifier
