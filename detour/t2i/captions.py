"""Caption cleaning and per-source caption sampling for the mixed T2I data (stage A caption check).

Findings this follows (36 samples per source, claim-by-claim check):
  * BLIP3o long captions (SA-1B, JourneyDB) are accurate (1/36 wrong each) but 97-99% open with "The image depicts ..."
    and most close with "The overall ... ." -> strip both; derive the short caption from the first sentence(s).
  * The most common real error in good captions is quoted / "reads ..." text that is not in the image (gibberish read
    as words, invented signs) -> drop the sentences that quote text.
  * CJK text leaks into some captions -> such a caption variant is not used.
  * SA-1B blurs every face; captions never say so -> SA-1B samples whose caption mentions people are skipped.
"""
import random
import re

_CJK = re.compile(r'[぀-ヿ㐀-䶿一-鿿가-힯＀-￯]')
_OPENER = re.compile(
    r'^\s*(?:in )?(?:the|this) (?:image|photo|photograph|picture|scene|artwork|illustration|painting|digital artwork|'
    r'digital illustration|render|rendering|close-up(?: photo(?:graph)?)?)\s+'
    r'(?:depicts|shows|features|captures|presents|portrays|displays|showcases|is|appears to (?:be|show|depict))\s+', re.I)
_CLOSER = re.compile(
    r'(?:^|(?<=[.!?]))\s*(?:the overall|overall,|the image (?:conveys|evokes|exudes|creates|has)|this image (?:conveys|evokes))'
    r'[^.!?]*[.!?]', re.I)
_QUOTE = re.compile(r'"[^"]{2,}"|“[^”]{2,}”|\b(?:the (?:word|words|text|letters|phrase|inscription|sign reads)|reads|'
                    r'reading|that says|which says|labeled|labelled|written|inscribed|spelled)\b', re.I)
_SENT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"“])')
PERSON = re.compile(
    r'\b(?:person|people|persons|man|men|woman|women|boy|boys|girl|girls|child|children|kid|kids|baby|babies|toddler|'
    r'crowd|crowds|pedestrians?|tourists?|visitors?|workers?|individuals?|human|humans|figure|figures|players?|riders?|'
    r'cyclists?|drivers?|vendors?|customers?|shoppers?|spectators?|audience|couple|family|families|guy|lady|ladies|'
    r'gentleman|gentlemen|someone|passers?-?by|students?|soldiers?|police(?:man|men|woman)?|officers?|performers?|'
    r'dancers?|musicians?|athletes?|face|faces)\b', re.I)


def has_cjk(text):
    return bool(_CJK.search(text))


_LOWER_START = re.compile(r'([.!?]\s+)([a-z])')


def tidy(text):
    """Collapse whitespace, sentence case (Florence-2 / InternVL2 captions often start sentences in lowercase)."""
    text = ' '.join(str(text).split())
    text = _LOWER_START.sub(lambda m: m.group(1) + m.group(2).upper(), text)
    return text[:1].upper() + text[1:] if text else text


def strip_boilerplate(text):
    """'The image depicts a busy market. ... The overall mood is lively.' -> 'A busy market. ...'"""
    text = ' '.join(str(text).split())
    text = _OPENER.sub('', text, count=1)
    text = _CLOSER.sub('', text).strip()
    return tidy(text)


def drop_quoted(text):
    """Remove the sentences that quote or 'read' text (the main source of false claims in otherwise good captions).
    If the first sentence does, the caption is unusable ('' ): it names the subject, and the rest would start
    mid-description (5.5% of SA-1B, 1.1% of JourneyDB captions)."""
    sents = _SENT.split(text)
    if not sents or _QUOTE.search(sents[0]):
        return ''
    return ' '.join(s for s in sents if not _QUOTE.search(s))


def first_sentences(text, min_words=8, max_words=40):
    """Short caption from a dense one: first sentence, plus the next while still under min_words."""
    out, n = [], 0
    for s in _SENT.split(text):
        w = len(s.split())
        if out and n + w > max_words:
            break
        out.append(s); n += w
        if n >= min_words:
            break
    return ' '.join(out)


def clean_dense(text):
    """Dense caption ready for training, or '' if unusable."""
    if not text or has_cjk(text):
        return ''
    return tidy(drop_quoted(strip_boilerplate(text)))


def pick(dense, shorts, p_dense, rng=random):
    """Choose one caption: the dense one with probability p_dense (if any), else a random usable short one."""
    shorts = [s for s in shorts if s]
    if dense and (not shorts or rng.random() < p_dense):
        return dense
    return rng.choice(shorts) if shorts else dense


def blip3o_caption(raw, p_dense=0.6, rng=random):
    """BLIP3o long caption (SA-1B / JourneyDB) -> training caption (dense, or its cleaned first sentence(s))."""
    dense = clean_dense(raw)
    return pick(dense, [first_sentences(dense)] if dense else [], p_dense, rng)


def megalith_caption(caps, p_dense=0.6, rng=random):
    """caps: {'long': InternVL2 long, 'short': [InternVL2 short, Florence-2 short]} -> training caption."""
    dense = clean_dense(caps.get('long', ''))
    shorts = [tidy(s) for s in caps.get('short', []) if s and not has_cjk(s)]
    return pick(dense, shorts, p_dense, rng)
