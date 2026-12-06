"""
Bilingual (Nepali / English) SMS alerts for drivers, bus operators and traffic police.

Providers:
  dryrun  - print messages only (default, safe for testing)
  sparrow - Sparrow SMS, a Nepali SMS gateway (set SPARROW_TOKEN, SPARROW_FROM)
  twilio  - Twilio (set TWILIO_SID, TWILIO_TOKEN, TWILIO_FROM)

Check your provider's current API documentation before going live.
Nepali text is sent as Unicode: one SMS holds about 70 characters, so long
messages are split into several parts and cost more.
"""
import csv
import os

LEVELS = ["LOW", "MODERATE", "HIGH", "VERY HIGH"]
NE_LEVEL = {"LOW": "न्यून", "MODERATE": "मध्यम", "HIGH": "उच्च", "VERY HIGH": "अति उच्च"}
NE_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")
SMS_LEVELS = {"HIGH", "VERY HIGH"}   # MODERATE goes to the dashboard only


def level_for(prob, thresholds):
    for lv in ("VERY HIGH", "HIGH", "MODERATE"):
        if prob >= thresholds[lv]:
            return lv
    return "LOW"


def compose(seg, road, date_str, lang="ne", road_ne=None):
    a, b = seg["km_start"], seg["km_end"]
    if lang == "ne":
        km = f"{a:.1f}-{b:.1f}".translate(NE_DIGITS)
        return (f"पहिरो चेतावनी ({NE_LEVEL[seg['level']]}): {road_ne or road} कि.मि. {km} मा आगामी ७२ घण्टामा "
                f"पहिरोको जोखिम। रातिको यात्रा नगर्नुहोस्, ट्राफिक प्रहरीको निर्देशन मान्नुहोस्।")
    return (f"LANDSLIDE ALERT ({seg['level']}): {road} km {a:.1f}-{b:.1f}, risk in next 72 h "
            f"from {date_str}. Avoid night travel; follow traffic police instructions.")


def load_subscribers(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def wants(sub, seg_id):
    s = sub.get("segments", "all").strip()
    return s == "all" or str(seg_id) in [x.strip() for x in s.split(";")]


def send(to, text, provider):
    if provider == "dryrun":
        return {"to": to, "status": "dry-run"}
    if provider == "sparrow":
        import requests
        r = requests.post("http://api.sparrowsms.com/v2/sms/", data={
            "token": os.environ["SPARROW_TOKEN"], "from": os.environ["SPARROW_FROM"],
            "to": to, "text": text}, timeout=20)
        return {"to": to, "status": r.status_code, "body": r.text[:200]}
    if provider == "twilio":
        from twilio.rest import Client
        c = Client(os.environ["TWILIO_SID"], os.environ["TWILIO_TOKEN"])
        m = c.messages.create(to=to, from_=os.environ["TWILIO_FROM"], body=text)
        return {"to": to, "status": m.status}
    raise ValueError(f"unknown provider {provider}")


def dispatch(segments, road, date_str, provider, subscribers_csv, road_ne=None):
    """Send one message per subscriber per HIGH / VERY HIGH segment."""
    log = []
    subs = load_subscribers(subscribers_csv)
    for seg in segments:
        if seg["level"] not in SMS_LEVELS:
            continue
        for sub in subs:
            if not wants(sub, seg["id"]):
                continue
            text = compose(seg, road, date_str, sub.get("lang", "ne"), road_ne)
            res = send(sub["phone"], text, provider)
            log.append({**res, "segment": seg["id"], "level": seg["level"], "text": text})
    return log
