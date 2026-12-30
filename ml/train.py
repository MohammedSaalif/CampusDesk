"""CampusDesk model training and evaluation.

Reproduce in a fresh copy with Python 3.12 and the training packages in the project README.
Training is optional. The supplied HTML already contains the selected weights.
"""

import os

os.environ.update(
    CUDA_VISIBLE_DEVICES="-1",
    TF_ENABLE_ONEDNN_OPTS="0",
    TF_NUM_INTRAOP_THREADS="1",
    TF_NUM_INTEROP_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
)
import re
import json
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parent
TEAMS = {
    "Assessment": "Assessment Team",
    "Attendance": "Attendance Coordinator",
    "Schedule": "Academic Coordinator",
    "Technical": "IT Support",
}
LABELS = list(TEAMS)
LINEAR = "TF-IDF + Logistic Regression"
SEED = 42

# Domain synonyms normalize wording, never assign a class or set a probability.
# The same rules are exported for the client. No outside tickets enter training.
FILLER = """a an the i me my mine we our us your you he she it its myself
please kindly pls plz hi hey hello dear sir madam maam thanks thank thankyou
can could would should may might do does did am is are was were be been being
have has had to of in on at this that these those as just really much very
help need want tell know let give someone somebody anyone anybody explain
and but so for there here with about some any also still get got from by
troubleshoot trouble shoot assist assistance guide guidance""".split()
ALIASES = {
    "crashing": "crash crashed crashes crashing",
    "error": "errors exception exceptions bug bugs",
    "working": "works",
    "fails": "failure failures failed failing",
    "stops": "freeze freezing freezes frozen hangs stuck unresponsive stopped",
    "code": "program programs script scripts",
    "computer": "computers laptop pc machine desktop",
    "portal": "website site lms",
    "login": "signin logon authentication",
    "install": "installation installing installed",
    "connection": "connect connectivity connections",
    "microphone": "mic microphones",
    "assignment": "assignments homework coursework assigment",
    "assessment": "assessments examination examinations exam exams test tests",
    "marks": "marking grades grade scores score points",
    "submit": "submissions submission submitted submitting",
    "graded": "grading evaluated evaluation assessed",
    "recheck": "regrade reevaluate revaluation",
    "quiz": "quizzes",
    "attendance": "presence attendence attendanse attendanc",
    "absent": "absence absences absentee",
    "leave": "leaves vacation",
    "attend": "attended attending",
    "class": "classes lecture lectures",
    "session": "sessions workshop workshops",
    "schedule": "timetable calendar timings timing schedules itinerary",
    "time": "times",
    "cancelled": "cancel canceled cancellation",
    "room": "rooms classroom classrooms",
    "trainer": "instructor tutor lecturer",
}
CANON = {word: base for base, forms in ALIASES.items() for word in forms.split()}
PHRASES = {
    "log in": "login",
    "sign in": "login",
    "roll call": "attendance",
    "time off": "leave",
    "wi fi": "wireless",
    "can t": "cannot",
    "cant": "cannot",
    "won t": "cannot",
    "doesn t": "not",
    "didn t": "not",
    "don t": "not",
}


def one_edit(a, b):
    """Allow one insertion, deletion, substitution or adjacent swap."""
    if len(a) > len(b):
        a, b = b, a
    if len(b) - len(a) > 1:
        return False
    if len(a) != len(b):
        return any(a == b[:i] + b[i + 1 :] for i in range(len(b)))
    diff = [i for i in range(len(a)) if a[i] != b[i]]
    if len(diff) == 1:
        return True
    if len(diff) == 2:
        i, j = diff
        return j == i + 1 and a[i] == b[j] and a[j] == b[i]
    return False


def correct(token, vocab):
    if 6 <= len(token) <= 20 and token not in vocab:
        matches = [v for v in vocab if len(v) >= 5 and one_edit(token, v)]
        if len(matches) == 1:
            return matches[0]
    return token


def normalize(message, vocab=()):
    text = " ".join(re.findall("[a-z0-9]+", message.lower()))
    for phrase, replacement in PHRASES.items():
        text = (
            (" " + text + " ")
            .replace(" " + phrase + " ", " " + replacement + " ")
            .strip()
        )
    return " ".join(
        correct(CANON.get(x, x), vocab) for x in text.split() if x not in FILLER
    )


def load():
    source = ROOT / "Student_Helpdesk_Tickets.csv"
    if not source.is_file():
        raise SystemExit("Retraining requires the supplied course CSV in ml/Student_Helpdesk_Tickets.csv. For the demo, open public/index.html.")
    df = pd.read_csv(source)
    assert list(df.columns) == ["ticket_id", "message", "category", "split"]
    clean = (
        df.message.str.lower().str.replace("[^a-z0-9]+", " ", regex=True).str.strip()
    )
    print("Missing values", df.isna().sum().to_dict())
    print(
        "Duplicate IDs, messages, normalized messages:",
        df.ticket_id.duplicated().sum(),
        df.message.duplicated().sum(),
        clean.duplicated().sum(),
    )
    counts = pd.crosstab(df.category, df.split)[["train", "validation", "test"]]
    print(counts)
    assert not df.isna().any().any() and df.ticket_id.is_unique and clean.is_unique
    assert not clean.eq("").any() and len(df) == 240
    assert list(counts.index) == LABELS and (counts.values == [40, 8, 12]).all()
    return tuple(df[df.split == s].copy() for s in counts.columns)


def prepare(series, pipe):
    # Only correct toward unambiguous words from the fitted training vocabulary.
    vocab = pipe["features"].transformer_list[0][1].vocabulary_
    return series.map(lambda s: normalize(s, vocab))


def fit_linear(train, weight=1.5, C=12):
    features = FeatureUnion(
        [
            ("words", TfidfVectorizer()),
            ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
        ],
        transformer_weights={"words": 1.0, "chars": weight},
    )
    pipe = Pipeline(
        [("features", features), ("lr", LogisticRegression(C=C, max_iter=500))]
    )
    pipe.fit(train.message.map(normalize), train.category)
    assert list(pipe.classes_) == LABELS
    return pipe


def metrics(actual, predicted):
    return dict(
        accuracy=accuracy_score(actual, predicted),
        macro_f1=f1_score(
            actual, predicted, labels=LABELS, average="macro", zero_division=0
        ),
    )


def fit_gru(train, valid):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    enc = LabelEncoder().fit(train.category)
    assert enc.classes_.tolist() == LABELS
    vectorize = layers.TextVectorization(output_mode="int", output_sequence_length=40)
    vectorize.adapt(tf.constant(train.message.tolist()))

    def tokens(part):
        return vectorize(tf.constant(part.message.tolist())).numpy()

    x_train, x_val = tokens(train), tokens(valid)
    assert x_train.shape == (160, 40) and x_val.shape == (32, 40)
    gru = keras.Sequential(
        [
            keras.Input(shape=(40,), dtype="int64"),
            layers.Embedding(len(vectorize.get_vocabulary()), 48, mask_zero=True),
            layers.GRU(32),
            layers.Dense(4, activation="softmax"),
        ]
    )
    gru.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.006),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    def batches(x, y, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices((x, enc.transform(y)))
        if shuffle:
            ds = ds.shuffle(len(y), seed=SEED)
        options = tf.data.Options()
        options.threading.private_threadpool_size = 1
        return ds.batch(16).with_options(options)

    history = gru.fit(
        batches(x_train, train.category, True),
        epochs=10,
        verbose=2,
        shuffle=False,
        validation_data=batches(x_val, valid.category),
    )

    def predict(part):
        return gru(tokens(part), training=False).numpy()

    return predict, pd.DataFrame(history.history).to_dict("records")


def export_params(pipe):
    """Preserve the exact concatenation order from FeatureUnion."""
    lr = pipe["lr"]
    model = dict(
        labels=LABELS,
        teams=TEAMS,
        threshold=0.60,
        weight=pipe["features"].transformer_weights["chars"],
        intercept=lr.intercept_.tolist(),
        filler=FILLER,
        aliases=CANON,
        phrases=PHRASES,
    )
    index = 0
    for name, vec in pipe["features"].transformer_list:
        model[name] = {}
        for token, idf in zip(vec.get_feature_names_out(), vec.idf_):
            model[name][token] = [float(idf), *lr.coef_[:, index].tolist()]
            index += 1
    assert index == lr.coef_.shape[1]
    return model


def validate(linear, valid, gru_metrics):
    val = {
        LINEAR: metrics(valid.category, linear.predict(prepare(valid.message, linear))),
        "GRU": gru_metrics,
    }
    winner = max(val, key=lambda name: val[name]["macro_f1"])
    print("Validation results", val, "Selected by validation macro F1", winner)
    return val, winner


def evaluate(test, validation, winner, probs, history):
    # No model fitting or further model calls here. All metrics reuse one pass.
    rows = []
    for name, p in probs.items():
        pred = np.array(LABELS)[p.argmax(axis=1)]
        rows.extend(
            [
                dict(model=name, split="validation", **validation[name]),
                dict(model=name, split="test", **metrics(test.category, pred)),
            ]
        )
        if name == winner:
            cm = confusion_matrix(test.category, pred, labels=LABELS)
            matrix = [
                dict(actual=label, **dict(zip(LABELS, row.tolist())))
                for label, row in zip(LABELS, cm)
            ]
            cases = [
                dict(ticket_id=i, category=y, prediction=str(z), top_score=float(q))
                for i, y, z, q in zip(
                    test.ticket_id, test.category, pred, p.max(axis=1)
                )
            ]
            print(pd.DataFrame(cm, index=LABELS, columns=LABELS))
    print(pd.DataFrame(rows).to_string(index=False))
    return dict(
        selected=winner, metrics=rows, history=history, matrix=matrix, cases=cases
    )


def update_html(linear, stats):
    if stats["selected"] != LINEAR:
        raise ValueError(
            "The bundled browser scorer supports the selected linear pipeline only."
        )
    page = ROOT.parent / "public" / "index.html"
    prefix, rest = page.read_text(encoding="utf-8").split(
        '<script id="parameters" type="application/json">', 1
    )
    old, suffix = rest.split("</script>", 1)
    data = json.loads(old)
    data.update(model=export_params(linear), stats=stats)
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    page.write_text(
        prefix
        + '<script id="parameters" type="application/json">'
        + payload
        + "</script>"
        + suffix,
        encoding="utf-8",
    )


def run():
    train, valid, test = load()
    linear = fit_linear(train)
    print(
        "Baseline validation:",
        metrics(valid.category, linear.predict(prepare(valid.message, linear))),
    )
    gru_predict, history = fit_gru(train, valid)
    gru_pred = np.array(LABELS)[gru_predict(valid).argmax(axis=1)]
    val, winner = validate(linear, valid, metrics(valid.category, gru_pred))
    test_probs = {
        LINEAR: linear.predict_proba(prepare(test.message, linear)),
        "GRU": gru_predict(test),
    }
    stats = evaluate(test, val, winner, test_probs, history)
    update_html(linear, stats)


if __name__ == "__main__":
    run()
