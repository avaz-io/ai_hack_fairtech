"""All user-facing texts (uz / ru / en). Wording: "signs of a violation", never "proven".

  t("level.critical", "ru")                      -> "Критический риск"
  explain_flag(flag_dict, "en")                  -> (title, detail) with the flag's numbers filled in
  model_confidence_text(0.93, "high", "uz")      -> "Model ishonchi: 93% (yuqori)"
"""
from __future__ import annotations

import math

LANGS = ("uz", "ru", "en")
DEFAULT_LANG = "uz"

TEXTS: dict[str, dict[str, str]] = {
    # ---- risk levels
    "level.critical": {"uz": "Kritik xavf", "ru": "Критический риск", "en": "Critical risk"},
    "level.serious": {"uz": "Jiddiy xavf", "ru": "Серьёзный риск", "en": "Serious risk"},
    "level.warning": {"uz": "Ogohlantirish", "ru": "Предупреждение", "en": "Warning"},
    "level.ok": {"uz": "Belgilar aniqlanmadi", "ru": "Признаков не выявлено", "en": "No signs found"},
    # ---- model confidence levels (how sure the classifier is; the business trust score is further below)
    "confidence.high": {"uz": "yuqori", "ru": "высокая", "en": "high"},
    "confidence.medium": {"uz": "o'rtacha", "ru": "средняя", "en": "medium"},
    "confidence.low": {"uz": "past", "ru": "низкая", "en": "low"},
    "model_confidence": {"uz": "Model ishonchi: {p} ({level})", "ru": "Уверенность модели: {p} ({level})",
                         "en": "Model confidence: {p} ({level})"},
    "model_unavailable": {"uz": "Model o'qitilmagan — faqat qoidalar bo'yicha baholandi.",
                          "ru": "Модель не обучена — оценка только по правилам.",
                          "en": "No trained model — assessed by the rules only."},
    "unusual": {"uz": "Odatiy bo'lmagan aksiya (anomaliya)", "ru": "Нетипичная акция (аномалия)",
                "en": "Unusual promotion (anomaly)"},
    "damped": {"uz": "Model bu belgilarni oddiy narx tebranishiga o'xshatdi, shuning uchun ularning vazni kamaytirildi.",
               "ru": "Модель считает эти признаки похожими на обычные колебания цены, поэтому их вес снижен.",
               "en": "The model sees these signs as likely ordinary price fluctuation, so their weight was reduced."},
    "risk_score": {"uz": "Xavf darajasi: {score}/100", "ru": "Уровень риска: {score}/100", "en": "Risk score: {score}/100"},
    "disclaimer": {"uz": "Bu qoidabuzarlik belgilari, isbotlangan fakt emas. Yakuniy xulosani vakolatli organ chiqaradi.",
                   "ru": "Это признаки нарушения, а не доказанный факт. Окончательное решение принимает уполномоченный орган.",
                   "en": "These are signs of a violation, not proof. The final decision is made by the competent authority."},
    "legal_basis": {"uz": "Chakana savdo qoidalari (VM 13.02.2003 y. №75, 21.10.2025 tahririda)",
                    "ru": "Правила розничной торговли (ПКМ от 13.02.2003 №75, в ред. от 21.10.2025)",
                    "en": "Retail trade rules (Cabinet of Ministers resolution No.75 of 13.02.2003, as amended 21.10.2025)"},
    "agri_exempt": {"uz": "Qishloq xo'jaligi mahsuloti: 30 kunlik eng past narx qoidasi qo'llanilmaydi.",
                    "ru": "Сельхозпродукция: правило минимальной цены за 30 дней не применяется.",
                    "en": "Agricultural product: the 30-day lowest-price rule does not apply."},
    "insufficient_history": {"uz": "30 kunlik tarix yetarli emas ({days} kun) — 30 kunlik qoida tekshirilmadi.",
                             "ru": "Недостаточно истории за 30 дней ({days} дн.) — правило 30 дней не проверено.",
                             "en": "Not enough 30-day history ({days} days) — the 30-day rule was not checked."},

    # ---- business trust score (trust.py)
    "trust.high": {"uz": "Yuqori ishonch", "ru": "Высокое доверие", "en": "High trust"},
    "trust.medium": {"uz": "O'rtacha ishonch", "ru": "Среднее доверие", "en": "Medium trust"},
    "trust.low": {"uz": "Past ishonch", "ru": "Низкое доверие", "en": "Low trust"},
    "trust.very_low": {"uz": "Juda past ishonch", "ru": "Очень низкое доверие", "en": "Very low trust"},
    "trust.not_assessed": {"uz": "Baholanmadi", "ru": "Не оценивался", "en": "Not assessed"},
    "trust_score": {"uz": "Ishonchlilik reytingi: {score}/100", "ru": "Рейтинг доверия: {score}/100",
                    "en": "Trust score: {score}/100"},
    # "label: number" wording, so it reads right for any count (1 promotion, 2 promotions...)
    "trust.summary": {
        "uz": "Tekshirilgan aksiyalar: {promotions}. Qoidabuzarlik belgilari aniqlangan aksiyalar: {counted} "
              "(eng yuqori xavf {worst}/100).",
        "ru": "Проверено акций: {promotions}. Акций с признаками нарушения: {counted} (наибольший риск {worst}/100).",
        "en": "Promotions checked: {promotions}. With signs of a violation: {counted} (highest risk {worst}/100)."},
    "trust.clean": {"uz": "Tekshirilgan aksiyalar: {promotions}. Qoidabuzarlik belgilari aniqlanmadi.",
                    "ru": "Проверено акций: {promotions}. Признаков нарушения не выявлено.",
                    "en": "Promotions checked: {promotions}. No signs of a violation found."},
    "trust.no_promotions": {"uz": "Ma'lumotlarda bu korxonaning aksiyalari yo'q, shuning uchun reyting hisoblanmadi.",
                            "ru": "В данных нет акций этой организации, поэтому рейтинг не рассчитан.",
                            "en": "The data has no promotions by this business, so no trust score was computed."},
    "trust.model_only": {
        "uz": "Faqat model shubhali deb topgan aksiyalar: {n}. Qoidalar bo'yicha dalil bo'lmagani uchun ular "
              "reytingga ta'sir qilmaydi.",
        "ru": "Акций, отмеченных только моделью: {n}. Без доказательств по правилам они не влияют на рейтинг.",
        "en": "Promotions flagged by the model alone: {n}. Without rule-based evidence they do not affect the score."},
    "trust.method": {
        "uz": "Reyting 100 dan boshlanadi. Qoidabuzarlik belgilari bor har bir aksiya qolgan ballardan o'z xavf "
              "ulushini oladi: xavfi 45 bo'lgan bitta aksiya reytingni 55 ga, ikkitasi 30 ga tushiradi. Belgilarsiz "
              "aksiyalar reytingni o'zgartirmaydi.",
        "ru": "Рейтинг начинается со 100. Каждая акция с признаками нарушения забирает свою долю риска от оставшихся "
              "баллов: одна акция с риском 45 снижает рейтинг до 55, две — до 30. Акции без признаков рейтинг не "
              "меняют.",
        "en": "The score starts at 100. Each promotion with signs of a violation takes its risk share of the points "
              "left: one promotion at risk 45 brings it to 55, two bring it to 30. Promotions without signs do not "
              "change it."},
    "trust.decay": {
        "uz": "Eski qoidabuzarliklar kamroq hisoblanadi: aksiya tugaganidan keyin {full} kun to'liq, so'ng {end} "
              "kungacha asta-sekin {min_pct}% gacha kamayadi.",
        "ru": "Давние нарушения учитываются слабее: {full} дн. после окончания акции — полностью, затем вес "
              "постепенно снижается до {min_pct}% к {end}-му дню.",
        "en": "Older violations count for less: in full for {full} days after the promotion ends, then gradually "
              "down to {min_pct}% at {end} days."},
    "trust.decayed": {"uz": "Vaqt o'tishi hisobga olinmasa, reyting {score}/100 bo'lardi.",
                      "ru": "Без учёта давности рейтинг был бы {score}/100.",
                      "en": "Without the time decay the score would be {score}/100."},

    # ---- alerts (alerts.py): statuses, kinds, trust thresholds, refusals
    "alert.status.new": {"uz": "Yangi", "ru": "Новое", "en": "New"},
    "alert.status.sent_to_business": {"uz": "Korxonaga yuborildi", "ru": "Направлено организации",
                                      "en": "Sent to the business"},
    "alert.status.business_responded": {"uz": "Korxona javob berdi", "ru": "Получен ответ организации",
                                        "en": "Business responded"},
    "alert.status.closed": {"uz": "Yopildi", "ru": "Закрыто", "en": "Closed"},
    "alert.status.escalated": {"uz": "Keyingi bosqichga o'tkazildi", "ru": "Передано на следующий этап",
                               "en": "Escalated"},
    "alert.kind.promotion": {"uz": "Aksiyada qoidabuzarlik belgilari", "ru": "Признаки нарушения в акции",
                             "en": "Signs of a violation in a promotion"},
    "alert.kind.trust": {"uz": "Ishonchlilik reytingi chegaradan past", "ru": "Рейтинг доверия ниже порога",
                         "en": "Trust score below a threshold"},
    "alert.kind.review": {"uz": "Model shubhasi: xodim ko'rib chiqishi kerak",
                          "ru": "Подозрение модели: нужна проверка сотрудником",
                          "en": "Model suspicion: needs a human review"},
    "alert.review": {
        "uz": "Model bu aksiyani shubhali deb hisoblaydi (ehtimollik {p}), lekin hech bir qoida ishlamadi. Korxonaga "
              "xabar yuborilmaydi va reytingi o'zgarmaydi; Qo'mita xodimi ko'rib chiqadi.",
        "ru": "Модель считает акцию подозрительной (вероятность {p}), но ни одно правило не сработало. Организация "
              "не уведомляется, её рейтинг не меняется; решение принимает сотрудник Комитета.",
        "en": "The model finds this promotion suspicious (p = {p}), but no rule fired. The business is not notified "
              "and its trust score does not change; a Committee officer decides."},
    "threshold.warning": {
        "uz": "Ogohlantirish: ishonchlilik reytingi {score}/100, ya'ni {threshold} dan past.",
        "ru": "Предупреждение: рейтинг доверия {score}/100 — ниже {threshold}.",
        "en": "Warning: the trust score is {score}/100, below {threshold}."},
    "threshold.inspection": {
        "uz": "Tekshiruv tavsiya etiladi: ishonchlilik reytingi {score}/100, ya'ni {threshold} dan past.",
        "ru": "Рекомендуется проверка: рейтинг доверия {score}/100 — ниже {threshold}.",
        "en": "Inspection recommended: the trust score is {score}/100, below {threshold}."},
    "threshold.serious_case": {
        "uz": "Jiddiy holat: ishonchlilik reytingi {score}/100, ya'ni {threshold} dan past. Ish qo'zg'atish masalasini "
              "ko'rib chiqing.",
        "ru": "Серьёзный случай: рейтинг доверия {score}/100 — ниже {threshold}. Рассмотрите возбуждение дела.",
        "en": "Serious case: the trust score is {score}/100, below {threshold}. Consider opening a case."},
    "alert.response_due": {"uz": "Javob muddati: {due} gacha", "ru": "Срок ответа: до {due}",
                           "en": "Response due by {due}"},
    "alert.deadline_passed": {"uz": "Muddat o'tdi: {due} gacha javob berilmadi",
                              "ru": "Срок истёк: ответа не было до {due}",
                              "en": "Deadline passed: no response by {due}"},
    "alert.error.deadline_not_passed": {
        "uz": "{id}: korxonaning javob muddati hali tugamagan ({due} gacha). Keyingi bosqichga javobdan keyin yoki "
              "muddat o'tgach o'tkazish mumkin.",
        "ru": "{id}: срок ответа организации ещё не истёк (до {due}). Передать на следующий этап можно после ответа "
              "или по истечении срока.",
        "en": "{id}: the business's response deadline has not passed yet (due by {due}). Escalate after it responds "
              "or after the deadline."},
    "alert.error.unknown_id": {"uz": "{id} ogohlantirishi topilmadi.", "ru": "Уведомление {id} не найдено.",
                               "en": "Alert {id} not found."},
    "alert.error.bad_status": {
        "uz": "{id}: «{status}» holatida bu amalni bajarib bo'lmaydi (mumkin: {allowed}).",
        "ru": "{id}: в статусе «{status}» это действие недоступно (допустимо: {allowed}).",
        "en": "{id}: not allowed in status \"{status}\" (allowed from: {allowed})."},
    "alert.error.committee_only": {"uz": "{id} faqat Qo'mita uchun: u korxonaga yuborilmaydi.",
                                   "ru": "{id} — только для Комитета: организации не направляется.",
                                   "en": "{id} is for the Committee only: it never goes to the business."},
    "alert.error.empty_response": {"uz": "{id}: javob matni bo'sh bo'lmasligi kerak.",
                                   "ru": "{id}: текст ответа не может быть пустым.",
                                   "en": "{id}: the response text must not be empty."},

    # ---- flags: title + detail (placeholders = the flag's numbers)
    "flag.old_above_min30.title": {"uz": "Eski narx 30 kunlik eng past narxdan yuqori",
                                   "ru": "Старая цена выше минимальной цены за 30 дней",
                                   "en": "Old price above the 30-day lowest price"},
    "flag.old_above_min30.detail": {
        "uz": "Ko'rsatilgan eski narx {old_price} so'm, ammo chegirmadan oldingi 30 kunda eng past narx {min30} so'm "
              "bo'lgan ({min30_date}). Qoidaga ko'ra \"chegirmagacha narx\" sifatida aynan shu eng past narx "
              "ko'rsatilishi kerak.",
        "ru": "Указана старая цена {old_price} сум, но минимальная цена за 30 дней до скидки была {min30} сум "
              "({min30_date}). По правилам «цена до скидки» должна быть именно этой минимальной ценой.",
        "en": "The crossed-out price is {old_price} so'm, but the lowest price in the 30 days before the discount was "
              "{min30} so'm ({min30_date}). By the rules, the \"price before discount\" must be that lowest price."},
    "flag.old_never_charged.title": {"uz": "Eski narx bo'yicha savdo bo'lmagan", "ru": "По старой цене не продавали",
                                     "en": "Old price was never charged"},
    "flag.old_never_charged.detail": {
        "uz": "{old_price} so'mlik narx {from} – {to} oralig'idagi {days_checked} kunlik savdo cheklarida uchramaydi "
              "(eng yuqori sotuv narxi {max_paid_90d} so'm).",
        "ru": "Цена {old_price} сум не встречается в чеках за {days_checked} дней продаж с {from} по {to} "
              "(максимальная цена продажи {max_paid_90d} сум).",
        "en": "The price of {old_price} so'm does not appear in {days_checked} days of sales receipts from {from} to "
              "{to} (highest price charged: {max_paid_90d} so'm)."},
    "flag.impossible_markup.title": {"uz": "Eski narx xarid narxiga nisbatan juda yuqori",
                                     "ru": "Старая цена несоразмерна закупочной",
                                     "en": "Old price far above the purchase cost"},
    "flag.impossible_markup.detail": {
        "uz": "Elektron hisob-faktura bo'yicha xarid narxi {cost} so'm (QQSsiz, {cost_date}). Eski narx bo'yicha "
              "ustama {old_markup}x, do'konning odatdagi ustamasi esa {normal_markup_business}x.",
        "ru": "Закупочная цена по электронной счёт-фактуре {cost} сум (без НДС, {cost_date}). Наценка по старой цене "
              "{old_markup}x, тогда как обычная наценка магазина {normal_markup_business}x.",
        "en": "The purchase price on the e-invoice is {cost} so'm (excl. VAT, {cost_date}). The old price implies a "
              "{old_markup}x markup, while the shop's normal markup is {normal_markup_business}x."},
    "flag.pump.title": {"uz": "Aksiyadan oldin narx sun'iy oshirilgan", "ru": "Цена искусственно поднята перед акцией",
                        "en": "Price raised before the sale"},
    "flag.pump.detail": {
        "uz": "{raised_from} dan narx {base_price} so'mdan {pre_sale_price} so'mgacha (+{raise_pct}%) ko'tarilgan; "
              "bozordagi o'zgarish {market_raise_pct}%, xarid narxi o'zgarishi {cost_raise_pct}%. Keyin \"chegirma\" "
              "bilan narx {sale_price} so'mga qaytarilgan.",
        "ru": "С {raised_from} цена поднята с {base_price} до {pre_sale_price} сум (+{raise_pct}%); рынок изменился на "
              "{market_raise_pct}%, закупочная цена — на {cost_raise_pct}%. Затем «скидкой» цена возвращена к "
              "{sale_price} сум.",
        "en": "From {raised_from} the price went from {base_price} to {pre_sale_price} so'm (+{raise_pct}%), while the "
              "market moved {market_raise_pct}% and the purchase cost {cost_raise_pct}%. The \"discount\" then brought "
              "it back to {sale_price} so'm."},
    "flag.endless.title": {"uz": "Cheksiz aksiya", "ru": "Бесконечная акция", "en": "Endless sale"},
    "flag.endless.detail": {
        "uz": "Aksiya {promo_days} kun davom etmoqda, eski narx bo'yicha esa atigi {old_charged_days} kun sotilgan.",
        "ru": "Акция идёт {promo_days} дней, а по старой цене продавали всего {old_charged_days} дн.",
        "en": "The promotion has run for {promo_days} days, and the old price was charged on only {old_charged_days} days."},
    "flag.label_gap.title": {"uz": "E'lon qilingan chegirma haqiqiysiga mos emas",
                             "ru": "Заявленная скидка не совпадает с реальной",
                             "en": "Stated discount does not match the prices"},
    "flag.label_gap.detail": {
        "uz": "Yorliqda -{stated_pct}% yozilgan, narxlar bo'yicha haqiqiy chegirma -{real_pct}% "
              "({old_price} → {sale_price} so'm). Chegirma aniq ko'rsatilishi shart.",
        "ru": "На ценнике -{stated_pct}%, а по ценам скидка -{real_pct}% ({old_price} → {sale_price} сум). "
              "Скидка должна быть указана точно.",
        "en": "The tag says -{stated_pct}%, but the prices give -{real_pct}% ({old_price} → {sale_price} so'm). "
              "The discount must be stated exactly."},
    "flag.no_saving.title": {"uz": "Haqiqiy tejash yo'q", "ru": "Реальной экономии нет", "en": "No real saving"},
    "flag.no_saving.detail": {
        "uz": "Aksiya narxi {sale_price} so'm, oldingi 30 kundagi eng past narx esa {min30} so'm: haqiqiy tejash "
              "{real_saving_pct}%.",
        "ru": "Цена по акции {sale_price} сум, а минимальная цена за предыдущие 30 дней {min30} сум: реальная экономия "
              "{real_saving_pct}%.",
        "en": "The sale price is {sale_price} so'm and the lowest price of the previous 30 days was {min30} so'm: the "
              "real saving is {real_saving_pct}%."},
    "flag.above_fair_price.title": {"uz": "Eski narx adolatli narxdan yuqori", "ru": "Старая цена выше справедливой",
                                    "en": "Old price above the fair price"},
    "flag.above_fair_price.detail": {
        "uz": "Model hisobiga ko'ra bu do'kon uchun odatdagi narx taxminan {fair_price} so'm; eski narx {old_price} "
              "so'm (+{excess_pct}%).",
        "ru": "По оценке модели обычная цена в этом магазине около {fair_price} сум; старая цена {old_price} сум "
              "(+{excess_pct}%).",
        "en": "The model estimates this shop's normal price at about {fair_price} so'm; the old price is {old_price} "
              "so'm (+{excess_pct}%)."},
}

FLAG_KINDS = ("old_above_min30", "old_never_charged", "impossible_markup", "pump", "endless", "label_gap",
              "no_saving", "above_fair_price")
TRUST_LEVELS = ("high", "medium", "low", "very_low", "not_assessed")
ALERT_STATUSES = ("new", "sent_to_business", "business_responded", "closed", "escalated")
ALERT_KINDS = ("promotion", "trust", "review")
THRESHOLD_BANDS = ("warning", "inspection", "serious_case")


def _fmt(key: str, v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, float)):
        if key.endswith("_pct"):
            return f"{v:.1f}"
        if "markup" in key:
            return f"{v:.2f}"
        if key.endswith("_days") or key in ("days_checked", "promo_days", "coverage_days"):
            return f"{int(v)}"
        return f"{v:,.0f}".replace(",", " ")
    return str(v)


class _Safe(dict):
    def __missing__(self, key):
        return "—"


def t(key: str, lang: str = DEFAULT_LANG, **values) -> str:
    lang = lang if lang in LANGS else DEFAULT_LANG
    entry = TEXTS.get(key)
    if entry is None:
        return key
    text = entry.get(lang) or entry["en"]
    return text.format_map(_Safe({k: _fmt(k, v) for k, v in values.items()}))


def explain_flag(flag: dict, lang: str = DEFAULT_LANG) -> tuple[str, str]:
    kind = flag["kind"]
    return t(f"flag.{kind}.title", lang), t(f"flag.{kind}.detail", lang, **flag.get("numbers", {}))


def level_text(level: str, lang: str = DEFAULT_LANG) -> str:
    return t(f"level.{level}", lang)


def model_confidence_text(p: float | None, confidence: str | None, lang: str = DEFAULT_LANG) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)) or not confidence:
        return t("model_unavailable", lang)
    return TEXTS["model_confidence"][lang if lang in LANGS else DEFAULT_LANG].format(
        p=f"{p:.0%}", level=t(f"confidence.{confidence}", lang))


def explain_trust(row, lang: str = DEFAULT_LANG) -> tuple[str, str]:
    """(headline, detail) for one row of trust.trust_scores() (a dict or a pandas row)."""
    level = row.get("trust_level") or "not_assessed"
    if level == "not_assessed":
        return t("trust.not_assessed", lang), t("trust.no_promotions", lang)
    head = f"{t('trust_score', lang, score=row.get('trust_score'))} — {t(f'trust.{level}', lang)}"
    detail = t("trust.summary" if row.get("counted") else "trust.clean", lang, promotions=row.get("promotions"),
               counted=row.get("counted"), worst=row.get("worst_score"))
    before = row.get("trust_no_decay")
    if before is not None and before == before and before != row.get("trust_score"):   # skip None / NaN / equal
        detail += " " + t("trust.decayed", lang, score=before)
    if row.get("model_only"):
        detail += " " + t("trust.model_only", lang, n=row.get("model_only"))
    return head, detail


def check() -> list[str]:
    """Every key has all languages; every flag kind has a title and a detail; every trust level has a name."""
    problems = [f"{k}: missing {lang}" for k, v in TEXTS.items() for lang in LANGS if not v.get(lang)]
    for kind in FLAG_KINDS:
        for part in ("title", "detail"):
            if f"flag.{kind}.{part}" not in TEXTS:
                problems.append(f"flag.{kind}.{part}: missing")
    problems += [f"trust.{lv}: missing" for lv in TRUST_LEVELS if f"trust.{lv}" not in TEXTS]
    problems += [f"{k}: missing" for k in (*(f"alert.status.{s}" for s in ALERT_STATUSES),
                                           *(f"alert.kind.{k}" for k in ALERT_KINDS),
                                           *(f"threshold.{b}" for b in THRESHOLD_BANDS)) if k not in TEXTS]
    return problems
