"""Digits -> words for training text (TTS must say numbers; the ASR drafts write them as digits).

  from numwords import spell_numbers;  spell_numbers("miaka 20 iliyopita")  -> "miaka ishirini iliyopita"
Swahili by default; English when a neighbouring word is English (DJ Afro code-switches: "30 years back" ->
"thirty years back"). Handles 0..999,999,999, ordinals like "3rd" -> English, and "2nd"/"10%" roughly.
"""
import re

SW1 = "sifuri moja mbili tatu nne tano sita saba nane tisa".split()
SW10 = {1: "kumi", 2: "ishirini", 3: "thelathini", 4: "arobaini", 5: "hamsini", 6: "sitini", 7: "sabini", 8: "themanini", 9: "tisini"}
EN1 = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
       "seventeen eighteen nineteen").split()
EN10 = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}
ENGLISH = set("""years year months month days day hours hour minutes minute seconds second times dollars dollar pounds
million millions billion thousand hundred percent people men guys bullets cars miles kilometers kilometres meters
round rounds floor floors years' o'clock am pm back ago old the a and of to in on for with by at from is was are were
it this that these those only about over under more less than first last next""".split())


def sw(n):
    if n < 10: return SW1[n]
    if n < 100:
        t, u = divmod(n, 10); return SW10[t] + (f" na {SW1[u]}" if u else "")
    if n < 1000:
        h, r = divmod(n, 100); return f"mia {SW1[h]}" + (f" {sw(r)}" if r else "")
    if n < 1_000_000:
        k, r = divmod(n, 1000); return f"elfu {sw(k)}" + (f" {sw(r)}" if r else "")
    m, r = divmod(n, 1_000_000); return f"milioni {sw(m)}" + (f" {sw(r)}" if r else "")


def en(n):
    if n < 20: return EN1[n]
    if n < 100:
        t, u = divmod(n, 10); return EN10[t] + (f" {EN1[u]}" if u else "")
    if n < 1000:
        h, r = divmod(n, 100); return f"{EN1[h]} hundred" + (f" and {en(r)}" if r else "")
    if n < 1_000_000:
        k, r = divmod(n, 1000); return f"{en(k)} thousand" + (f" {en(r)}" if r else "")
    m, r = divmod(n, 1_000_000); return f"{en(m)} million" + (f" {en(r)}" if r else "")


ORD = {1: "first", 2: "second", 3: "third", 5: "fifth", 8: "eighth", 9: "ninth", 12: "twelfth"}


def spell_numbers(text):
    words = text.split()
    out = []
    for k, w in enumerate(words):
        m = re.fullmatch(r"(\d{1,9})(st|nd|rd|th|%)?([.,!?]?)", w.replace(",", "") if re.fullmatch(r"\d{1,3}(,\d{3})+[.,!?]?", w) else w)
        if not m: out.append(w); continue
        n, suf, punct = int(m.group(1)), m.group(2), m.group(3)
        near = {re.sub(r"\W", "", x.lower()) for x in words[max(0, k - 1):k] + words[k + 1:k + 2]}
        if suf in ("st", "nd", "rd", "th"):
            word = ORD.get(n, en(n) + "th") if n < 20 else en(n) + "th"
        elif suf == "%":
            word = (en(n) + " percent") if near & ENGLISH else ("asilimia " + sw(n))
        else:
            word = en(n) if near & ENGLISH else sw(n)
        out.append(word + punct)
    return " ".join(out)


if __name__ == "__main__":
    for t in ["miaka 20 iliyopita", "30 years back", "watu 125 walikufa", "round 3 titu gani", "elfu 2500 pesa", "3rd floor", "dola 1,500"]:
        print(f"{t!r} -> {spell_numbers(t)!r}")
