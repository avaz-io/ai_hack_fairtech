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
    "alert.action.send": {"uz": "Korxonaga yuborish", "ru": "Направить организации", "en": "Send to the business"},
    "alert.action.respond": {"uz": "Javob berish", "ru": "Ответить", "en": "Respond"},
    "alert.action.close": {"uz": "Yopish", "ru": "Закрыть", "en": "Close"},
    "alert.action.escalate": {"uz": "Keyingi bosqichga o'tkazish", "ru": "Передать на следующий этап",
                              "en": "Escalate"},

    # ---- web API (app.py): data note, business roles, chart series, supply chain
    "data.simulated": {"uz": "Modellashtirilgan demo ma'lumotlar: «(demo)» deb belgilangan korxonalar haqiqiy emas.",
                       "ru": "Смоделированные демо-данные: организации с пометкой «(demo)» вымышлены.",
                       "en": "Simulated demo data: businesses marked \"(demo)\" are fictional."},
    "role.manufacturer": {"uz": "Ishlab chiqaruvchi", "ru": "Производитель", "en": "Manufacturer"},
    "role.wholesaler": {"uz": "Ulgurji sotuvchi", "ru": "Оптовый поставщик", "en": "Wholesaler"},
    "role.retailer": {"uz": "Chakana sotuvchi", "ru": "Розничный продавец", "en": "Retailer"},
    "series.own_price": {"uz": "Do'kon narxi (cheklar bo'yicha)", "ru": "Цена магазина (по чекам)",
                         "en": "Shop's price (receipts)"},
    "series.old_price": {"uz": "Ustidan chizilgan eski narx (aksiya kunlari)",
                         "ru": "Зачёркнутая старая цена (дни акции)", "en": "Crossed-out old price (promotion days)"},
    "series.market_median": {"uz": "Boshqa do'konlardagi narx (mediana)", "ru": "Цена в других магазинах (медиана)",
                             "en": "Other shops' price (median)"},
    "series.purchase_cost": {"uz": "Xarid narxi (elektron hisob-faktura, QQSsiz)",
                             "ru": "Закупочная цена (электронная счёт-фактура, без НДС)",
                             "en": "Purchase cost (e-invoice, excl. VAT)"},
    "series.min30": {"uz": "Oldingi 30 kundagi eng past narx", "ru": "Минимальная цена за предыдущие 30 дней",
                     "en": "Lowest price of the previous 30 days"},
    "series.min30.note": {
        "uz": "Aksiya kunlarida — aksiya boshlanishidan oldingi 30 kundagi eng past narx: qoidaga ko'ra ustidan "
              "chizilgan eski narx aynan shu narx bo'lishi kerak.",
        "ru": "В дни акции — минимальная цена за 30 дней до её начала: по правилам зачёркнутая цена должна быть "
              "именно такой.",
        "en": "On promotion days: the lowest price of the 30 days before the promotion started; by the rules, the "
              "crossed-out price must be this price."},
    "chain.note": {
        "uz": "Hisob-fakturalardagi narxlar QQSsiz, do'kon narxlari QQS bilan ({vat}%). Ustama = sotish narxi / "
              "xarid narxi − 1 (do'kon uchun QQSsiz narx bo'yicha).",
        "ru": "Цены в счетах-фактурах — без НДС, цены магазинов — с НДС ({vat}%). Наценка = цена продажи / цена "
              "закупки − 1 (для магазина — по цене без НДС).",
        "en": "E-invoice prices exclude VAT, shop prices include it ({vat}%). Markup = selling price / purchase "
              "price − 1 (for a shop, from its price without VAT)."},

    # ---- customer: verdict for the discounts on a receipt
    "receipt.verdict.no_discount": {"uz": "Chegirma yo'q", "ru": "Без скидки", "en": "No discount"},
    "receipt.verdict.ok": {"uz": "Soxta chegirma belgilari aniqlanmadi", "ru": "Признаков ложной скидки не выявлено",
                           "en": "No signs of a fake discount found"},
    "receipt.verdict.signs": {"uz": "Soxta chegirma belgilari: {level}", "ru": "Признаки ложной скидки: {level}",
                              "en": "Signs of a fake discount: {level}"},
    "receipt.stated": {"uz": "Chekda: eski narx {old_price} so'm, to'langan narx {price_paid} so'm, chegirma {label}.",
                       "ru": "В чеке: старая цена {old_price} сум, оплачено {price_paid} сум, скидка {label}.",
                       "en": "On the receipt: old price {old_price} so'm, paid {price_paid} so'm, discount {label}."},
    "receipt.real": {
        "uz": "Aksiyadan oldingi 30 kunda eng past narx {min30} so'm bo'lgan ({min30_date}), demak haqiqiy chegirma: "
              "{real}.",
        "ru": "Минимальная цена за 30 дней до акции была {min30} сум ({min30_date}), значит реальная скидка: {real}.",
        "en": "The lowest price in the 30 days before the promotion was {min30} so'm ({min30_date}), so the real "
              "discount is {real}."},
    "receipt.headline": {"uz": "Yorliqda {stated}, haqiqiy chegirma: {real}",
                         "ru": "На ценнике {stated}, реальная скидка: {real}",
                         "en": "{stated} on the tag, real discount: {real}"},
    "receipt.restricted_signs": {
        "uz": "Belgilarning bir qismi sotuvchining soliq hujjatlaridan olingan; ularning tafsilotlari faqat Qo'mita "
              "uchun.",
        "ru": "Часть признаков получена из налоговых документов продавца; подробности доступны только Комитету.",
        "en": "Some of the signs come from the seller's tax documents; their details are for the Committee only."},
    "flag.pump.detail_public": {
        "uz": "{raised_from} dan narx {base_price} so'mdan {pre_sale_price} so'mgacha (+{raise_pct}%) ko'tarilgan, "
              "keyin \"chegirma\" bilan {sale_price} so'mga qaytarilgan.",
        "ru": "С {raised_from} цена поднята с {base_price} до {pre_sale_price} сум (+{raise_pct}%), затем «скидкой» "
              "возвращена к {sale_price} сум.",
        "en": "From {raised_from} the price went from {base_price} to {pre_sale_price} so'm (+{raise_pct}%); the "
              "\"discount\" then brought it back to {sale_price} so'm."},
    "receipt.advice.ask_records": {
        "uz": "Sotuvchidan oxirgi 30 kunlik narxlar yozuvini ko'rsatishni so'rang: sotuvchi uni saqlashi va xaridor "
              "talab qilganda ko'rsatishi shart.",
        "ru": "Попросите продавца показать записи о ценах за последние 30 дней: продавец обязан их хранить и "
              "показывать покупателю по требованию.",
        "en": "Ask the seller to show the price records of the last 30 days: the seller must keep them and show them "
              "to a customer on request."},
    "receipt.advice.keep": {"uz": "Chekni va iloji bo'lsa, narx yorlig'ining suratini saqlab qo'ying.",
                            "ru": "Сохраните чек и, если можете, фото ценника.",
                            "en": "Keep the receipt and, if you can, a photo of the price tag."},
    "receipt.advice.report": {
        "uz": "Raqobatni rivojlantirish va iste'molchilar huquqlarini himoya qilish qo'mitasiga chekni ilova qilib "
              "murojaat qilishingiz mumkin.",
        "ru": "Вы можете обратиться в Комитет по развитию конкуренции и защите прав потребителей, приложив чек.",
        "en": "You can report it to the Committee for the Development of Competition and Protection of Consumer "
              "Rights, attaching the receipt."},

    # ---- model report (models/report.md)
    "models.simulated": {
        "uz": "Barcha ko'rsatkichlar MODELLASHTIRILGAN ma'lumotlarda o'lchangan (generate_demo_data.py). Ular "
              "modellar kiritilgan qonuniyatlarni o'rganishini ko'rsatadi, haqiqiy chakana savdo ma'lumotlarida "
              "qanday ishlashini emas.",
        "ru": "Все показатели измерены на СМОДЕЛИРОВАННЫХ данных (generate_demo_data.py). Они показывают, что модели "
              "выучивают заложенные закономерности, а не то, как они работали бы на реальных данных розничной "
              "торговли.",
        "en": "All numbers are measured on SIMULATED data (generate_demo_data.py). They show that the models learn "
              "the injected patterns, not how they would perform on real retail data."},
    "models.set.test": {"uz": "TEST to'plami (boshqa korxonalar), belgilashlar o'zgartirilmagan (~3% xato)",
                        "ru": "Тестовая выборка (другие организации), разметка как есть (~3% ошибок)",
                        "en": "TEST set (different businesses), labels as given (~3% noise)"},
    "models.set.test_clean": {"uz": "TEST to'plami, xatosiz belgilashlar (ma'lumot uchun)",
                              "ru": "Тестовая выборка, разметка без ошибок (для справки)",
                              "en": "TEST set, clean labels (for reference)"},
    "models.set.demo": {"uz": "Qo'lda tuzilgan demo to'plam (data/)", "ru": "Ручной демо-набор (data/)",
                        "en": "Hand-made demo set (data/)"},
    "models.method.rules": {"uz": "Faqat qoidalar", "ru": "Только правила", "en": "Rules only"},
    "models.method.rules_fair": {"uz": "Qoidalar + adolatli narx belgisi", "ru": "Правила + признак справедливой цены",
                                 "en": "Rules + fair-price flag"},
    "models.method.model": {"uz": "Faqat model (p ≥ 0,5)", "ru": "Только модель (p ≥ 0,5)",
                            "en": "Model only (p ≥ 0.5)"},
    "models.method.combined_max": {"uz": "Birgalikda, oddiy max(qoida, 100·p)",
                                   "ru": "Совместно, простой max(правила, 100·p)",
                                   "en": "Combined, simple max(rule, 100·p)"},
    "models.method.combined": {"uz": "Birgalikda (yakuniy xavf ≥ 20) — qo'llaniladi",
                               "ru": "Совместно (итоговый риск ≥ 20) — используется",
                               "en": "Combined (final risk ≥ 20) — used"},
    "home.no_frontend": {
        "uz": "Chegirma Detektor API ishlamoqda. Veb-sahifa (static/index.html) hali tayyor emas; API tavsifi: /docs.",
        "ru": "API Chegirma Detektor работает. Веб-страница (static/index.html) ещё не готова; описание API — /docs.",
        "en": "The Chegirma Detektor API is running. The web page (static/index.html) is not built yet; the API is "
              "described at /docs."},

    # ---- API errors
    "api.error.data_missing": {
        "uz": "{dir} papkasida ma'lumotlar yo'q (topilmadi: {files}). Demo ma'lumotlarni yarating: "
              "python generate_demo_data.py",
        "ru": "В папке {dir} нет данных (не найдены: {files}). Создайте демо-данные: python generate_demo_data.py",
        "en": "No data in {dir} (missing: {files}). Generate the demo data: python generate_demo_data.py"},
    "api.error.data_error": {"uz": "{dir} papkasidagi ma'lumotlarni yuklab bo'lmadi: {error}",
                             "ru": "Не удалось загрузить данные из {dir}: {error}",
                             "en": "Could not load the data in {dir}: {error}"},
    "api.error.login_required": {
        "uz": "Demo kirish kerak: role=committee yoki role=business va stir=<STIR> (X-Role / X-Stir sarlavhalari "
              "yoki so'rov parametrlari).",
        "ru": "Нужен демо-вход: role=committee или role=business и stir=<ИНН> (заголовки X-Role / X-Stir или "
              "параметры запроса).",
        "en": "Demo login needed: role=committee, or role=business with stir=<STIR> (X-Role / X-Stir headers or "
              "query parameters)."},
    "api.error.unknown_role": {"uz": "Noma'lum rol «{role}»: committee yoki business bo'lishi kerak.",
                               "ru": "Неизвестная роль «{role}»: должна быть committee или business.",
                               "en": "Unknown role \"{role}\": use committee or business."},
    "api.error.stir_required": {"uz": "Korxona sifatida kirish uchun uning STIRi kerak (stir=...).",
                                "ru": "Для входа организации нужен её ИНН (stir=...).",
                                "en": "A business login needs its STIR (stir=...)."},
    "api.error.unknown_business": {"uz": "Ma'lumotlarda STIRi {stir} bo'lgan korxona yo'q.",
                                   "ru": "В данных нет организации с ИНН {stir}.",
                                   "en": "No business with STIR {stir} in the data."},
    "api.error.committee_required": {"uz": "Bu faqat Qo'mita uchun (role=committee).",
                                     "ru": "Это доступно только Комитету (role=committee).",
                                     "en": "This is for the Committee only (role=committee)."},
    "api.error.business_required": {"uz": "Bu faqat korxona uchun (role=business&stir=<STIR>).",
                                    "ru": "Это доступно только организации (role=business&stir=<ИНН>).",
                                    "en": "This is for a business only (role=business&stir=<STIR>)."},
    "api.error.unknown_promotion": {"uz": "{id} aksiyasi topilmadi.", "ru": "Акция {id} не найдена.",
                                    "en": "Promotion {id} not found."},
    "api.error.unknown_product": {"uz": "Ma'lumotlarda MXIK {mxik} bo'lgan mahsulot yo'q.",
                                  "ru": "В данных нет товара с ИКПУ {mxik}.",
                                  "en": "No product with MXIK {mxik} in the data."},
    "api.error.unknown_receipt": {
        "uz": "{id} cheki topilmadi. Demo chek raqami: R-<sotuvchi STIRi>-<yyyymmdd>-<MXIK>, masalan {example}.",
        "ru": "Чек {id} не найден. Демо-номер чека: R-<ИНН продавца>-<ггггммдд>-<ИКПУ>, например {example}.",
        "en": "Receipt {id} not found. Demo receipt ids look like R-<seller STIR>-<yyyymmdd>-<MXIK>, e.g. "
              "{example}."},
    "api.error.no_models": {
        "uz": "Modellar hisoboti yo'q (models/report.md). Lokal modellarni o'qiting: python train.py",
        "ru": "Нет отчёта о моделях (models/report.md). Обучите локальные модели: python train.py",
        "en": "No model report (models/report.md). Train the local models: python train.py"},
    "api.error.bad_request": {"uz": "Noto'g'ri so'rov: {fields}.", "ru": "Некорректный запрос: {fields}.",
                              "en": "Invalid request: {fields}."},
    "api.error.not_found": {"uz": "Topilmadi: {path}", "ru": "Не найдено: {path}", "en": "Not found: {path}"},
    "api.error.method_not_allowed": {"uz": "{method} usuli bu yerda ishlatilmaydi.",
                                     "ru": "Метод {method} здесь не поддерживается.",
                                     "en": "Method {method} is not allowed here."},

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
    # ---- the web page (static/index.html; GET /api/ui serves these)
    "ui.title": {"uz": "Chegirma Detektor", "ru": "Chegirma Detektor", "en": "Chegirma Detektor"},
    "ui.subtitle": {"uz": "Soxta chegirmalar belgilarini aniqlash",
                  "ru": "Выявление признаков фиктивных скидок",
                  "en": "Detecting signs of fake discounts"},
    "ui.role.label": {"uz": "Rol", "ru": "Роль", "en": "Role"},
    "ui.role.committee": {"uz": "Qo'mita", "ru": "Комитет", "en": "Committee"},
    "ui.role.business": {"uz": "Korxona", "ru": "Организация", "en": "Business"},
    "ui.role.customer": {"uz": "Xaridor", "ru": "Покупатель", "en": "Customer"},
    "ui.login_as": {"uz": "Demo kirish:", "ru": "Демо-вход:", "en": "Demo login:"},
    "ui.demo_banner": {"uz": "DEMO: simulyatsiya qilingan korxonalar.",
                     "ru": "ДЕМО: смоделированные организации.",
                     "en": "DEMO: simulated businesses."},
    "ui.loading": {"uz": "Yuklanmoqda…", "ru": "Загрузка…", "en": "Loading…"},
    "ui.error": {"uz": "Xatolik:", "ru": "Ошибка:", "en": "Error:"},
    "ui.back": {"uz": "Orqaga", "ru": "Назад", "en": "Back"},
    "ui.cancel": {"uz": "Bekor qilish", "ru": "Отмена", "en": "Cancel"},
    "ui.currency": {"uz": "so'm", "ru": "сум", "en": "so'm"},
    "ui.days": {"uz": "{n} kun", "ru": "{n} дн.", "en": "{n} days"},
    "ui.mxik": {"uz": "MXIK", "ru": "ИКПУ", "en": "MXIK"},
    "ui.tiles": {"uz": "Asosiy ko'rsatkichlar", "ru": "Основные показатели", "en": "Key figures"},
    "ui.tile.promotions": {"uz": "Tekshirilgan aksiyalar", "ru": "Проверено акций", "en": "Promotions checked"},
    "ui.tile.promotions_sub": {"uz": "Cheklar: {from} – {to}",
                             "ru": "Чеки за {from} – {to}",
                             "en": "Receipts {from} – {to}"},
    "ui.tile.flagged": {"uz": "Belgilar aniqlangan ulush", "ru": "Доля с признаками нарушения", "en": "Flagged share"},
    "ui.tile.flagged_sub": {"uz": "{total} ta aksiyadan {n} tasida qoidabuzarlik belgilari bor",
                          "ru": "{n} из {total} акций с признаками нарушения",
                          "en": "{n} of {total} promotions show signs of a violation"},
    "ui.tile.open_alerts": {"uz": "Ochiq ogohlantirishlar", "ru": "Открытые оповещения", "en": "Open alerts"},
    "ui.tile.open_alerts_sub": {"uz": "Korxona javobi kutilmoqda: {waiting}, muddati o'tgan: {late}",
                              "ru": "Ждут ответа организации: {waiting}, срок истёк: {late}",
                              "en": "Awaiting the business: {waiting}, deadline passed: {late}"},
    "ui.tile.serious_case": {"uz": "«Jiddiy holat»dagi korxonalar",
                           "ru": "Организации в «серьёзном случае»",
                           "en": "Businesses at \"serious case\""},
    "ui.tile.serious_case_sub": {"uz": "Baholangan {n} ta korxonadan: ishonch reytingi eng past chegaradan past",
                               "ru": "Из {n} оценённых: рейтинг доверия ниже самого низкого порога",
                               "en": "Of {n} assessed: trust score below the lowest threshold"},
    "ui.ranking.title": {"uz": "Ishonchlilik reytingi", "ru": "Рейтинг доверия", "en": "Trust ranking"},
    "ui.ranking.how": {"uz": "Reyting qanday hisoblanadi", "ru": "Как считается рейтинг", "en": "How the score works"},
    "ui.ranking.violations_of": {"uz": "Qoidabuzarliklar: belgilar aniqlangan aksiyalar / tekshirilgan aksiyalar.",
                               "ru": "Нарушения: акции с признаками нарушения / проверено акций.",
                               "en": "Violations: promotions with signs of a violation / promotions checked."},
    "ui.band.serious_case": {"uz": "Jiddiy holat", "ru": "Серьёзный случай", "en": "Serious case"},
    "ui.band.inspection": {"uz": "Tekshiruv", "ru": "Проверка", "en": "Inspection"},
    "ui.band.warning": {"uz": "Ogohlantirish", "ru": "Предупреждение", "en": "Warning"},
    "ui.col.business": {"uz": "Korxona", "ru": "Организация", "en": "Business"},
    "ui.col.trust": {"uz": "Ishonch reytingi", "ru": "Рейтинг доверия", "en": "Trust score"},
    "ui.col.violations": {"uz": "Qoidabuzarliklar", "ru": "Нарушения", "en": "Violations"},
    "ui.col.open_alerts": {"uz": "Ochiq ogohl.", "ru": "Откр. оповещ.", "en": "Open alerts"},
    "ui.col.score": {"uz": "Ball", "ru": "Балл", "en": "Score"},
    "ui.col.risk": {"uz": "Xavf", "ru": "Риск", "en": "Risk"},
    "ui.col.product": {"uz": "Mahsulot", "ru": "Товар", "en": "Product"},
    "ui.col.period": {"uz": "Davr", "ru": "Период", "en": "Period"},
    "ui.col.discount": {"uz": "Yorliqda → haqiqiy", "ru": "На ценнике → реально", "en": "Tag → real"},
    "ui.col.signs": {"uz": "Belgilar", "ru": "Признаки", "en": "Signs"},
    "ui.col.alert": {"uz": "Ogohlantirish", "ru": "Оповещение", "en": "Alert"},
    "ui.col.points": {"uz": "Ball (−)", "ru": "Баллы (−)", "en": "Points lost"},
    "ui.col.date": {"uz": "Sana", "ru": "Дата", "en": "Date"},
    "ui.col.receipt_id": {"uz": "Chek ID", "ru": "ID чека", "en": "Receipt ID"},
    "ui.col.price_paid": {"uz": "To'langan narx", "ru": "Оплачено", "en": "Price paid"},
    "ui.col.old_price_shown": {"uz": "Ko'rsatilgan eski narx", "ru": "Показанная старая цена", "en": "Old price shown"},
    "ui.col.label": {"uz": "Chegirma", "ru": "Скидка", "en": "Discount"},
    "ui.col.receipts": {"uz": "Cheklar", "ru": "Чеков", "en": "Receipts"},
    "ui.col.invoice": {"uz": "E-faktura", "ru": "ЭСФ", "en": "E-invoice"},
    "ui.col.seller": {"uz": "Sotuvchi", "ru": "Продавец", "en": "Seller"},
    "ui.col.buyer": {"uz": "Xaridor", "ru": "Покупатель", "en": "Buyer"},
    "ui.col.qty": {"uz": "Miqdor", "ru": "Кол-во", "en": "Qty"},
    "ui.col.unit_price": {"uz": "Birlik narxi (QQSsiz)", "ru": "Цена за ед. (без НДС)", "en": "Unit price (excl. VAT)"},
    "ui.col.vat": {"uz": "QQS", "ru": "НДС", "en": "VAT"},
    "ui.col.total": {"uz": "Jami (QQS bilan)", "ru": "Итого (с НДС)", "en": "Total (incl. VAT)"},
    "ui.alerts.title": {"uz": "Ogohlantirishlar", "ru": "Оповещения", "en": "Alerts"},
    "ui.alerts.all": {"uz": "Barcha holatlar ({n})", "ru": "Все статусы ({n})", "en": "All statuses ({n})"},
    "ui.alerts.none": {"uz": "Ogohlantirishlar yo'q.", "ru": "Оповещений нет.", "en": "No alerts."},
    "ui.alert.stated": {"uz": "yorliqda", "ru": "на ценнике", "en": "tag"},
    "ui.alert.response": {"uz": "Korxona javobi", "ru": "Ответ организации", "en": "Business's response"},
    "ui.alert.note": {"uz": "Qo'mita izohi", "ru": "Комментарий Комитета", "en": "Committee note"},
    "ui.alert.note_placeholder": {"uz": "Izoh (ixtiyoriy)…",
                                "ru": "Комментарий (необязательно)…",
                                "en": "Note (optional)…"},
    "ui.filter.status": {"uz": "Holat", "ru": "Статус", "en": "Status"},
    "ui.filter.level_all": {"uz": "Barcha xavf darajalari", "ru": "Все уровни риска", "en": "All risk levels"},
    "ui.filter.business_all": {"uz": "Barcha korxonalar", "ru": "Все организации", "en": "All businesses"},
    "ui.filter.category": {"uz": "Toifa", "ru": "Категория", "en": "Category"},
    "ui.filter.category_all": {"uz": "Barcha toifalar", "ru": "Все категории", "en": "All categories"},
    "ui.filter.search": {"uz": "Qidirish: mahsulot, korxona, MXIK…",
                       "ru": "Поиск: товар, организация, ИКПУ…",
                       "en": "Search: product, business, MXIK…"},
    "ui.promos.title": {"uz": "Aksiyalar (xavf bo'yicha)",
                      "ru": "Акции (по уровню риска)",
                      "en": "Promotions (riskiest first)"},
    "ui.promos.count": {"uz": "{total} tadan {n} tasi ko'rsatilmoqda",
                      "ru": "Показано {n} из {total}",
                      "en": "Showing {n} of {total}"},
    "ui.promos.none": {"uz": "Mos aksiyalar topilmadi.",
                     "ru": "Подходящих акций нет.",
                     "en": "No matching promotions."},
    "ui.export.alerts": {"uz": "CSV: ogohlantirishlar", "ru": "CSV: оповещения", "en": "CSV: alerts"},
    "ui.export.promotions": {"uz": "CSV: aksiyalar", "ru": "CSV: акции", "en": "CSV: promotions"},
    "ui.export.sep": {"uz": "CSV ajratgichi", "ru": "Разделитель CSV", "en": "CSV separator"},
    "ui.export.sep_semicolon": {"uz": "Ajratgich ; (Excel)",
                              "ru": "Разделитель ; (Excel)",
                              "en": "Separator ; (Excel)"},
    "ui.export.sep_comma": {"uz": "Ajratgich ,", "ru": "Разделитель ,", "en": "Separator ,"},
    "ui.biz.stir": {"uz": "STIR", "ru": "ИНН", "en": "STIR"},
    "ui.biz.lowered_by": {"uz": "Reytingni nima pasaytirdi",
                        "ru": "Что снизило рейтинг",
                        "en": "What lowered the score"},
    "ui.biz.nothing_lowered": {"uz": "Reytingni pasaytirgan aksiyalar yo'q.",
                             "ru": "Акций, снизивших рейтинг, нет.",
                             "en": "No promotion lowered the score."},
    "ui.biz.weight": {"uz": "eskirgani uchun {w}% vazn bilan",
                    "ru": "учтено с весом {w}% (давность)",
                    "en": "counted at {w}% (age)"},
    "ui.biz.promotions": {"uz": "Aksiyalari", "ru": "Акции организации", "en": "Its promotions"},
    "ui.biz.alerts": {"uz": "Ogohlantirishlari", "ru": "Оповещения организации", "en": "Its alerts"},
    "ui.promo.chain_link": {"uz": "Ta'minot zanjiri", "ru": "Цепочка поставок", "en": "Supply chain"},
    "ui.promo.stated": {"uz": "E'lon qilingan: {label} ({old} → {sale})",
                      "ru": "Заявлено: {label} ({old} → {sale})",
                      "en": "Stated: {label} ({old} → {sale})"},
    "ui.promo.vs_min30": {"uz": "Oldingi 30 kundagi eng past narxga ({min30}) nisbatan haqiqiy chegirma: {real}",
                        "ru": "Реальная скидка от минимальной цены за 30 дней ({min30}): {real}",
                        "en": "Real discount against the lowest price of the previous 30 days ({min30}): {real}"},
    "ui.promo.no_min30": {"uz": "30 kunlik eng past narxni aniqlab bo'lmadi.",
                        "ru": "Минимальную цену за 30 дней определить нельзя.",
                        "en": "The 30-day lowest price cannot be determined."},
    "ui.score.rule": {"uz": "Qoidalar bo'yicha ball", "ru": "Балл по правилам", "en": "Rule score"},
    "ui.score.model": {"uz": "Model ehtimoli", "ru": "Вероятность по модели", "en": "Model probability"},
    "ui.score.final": {"uz": "Yakuniy ball", "ru": "Итоговый балл", "en": "Final score"},
    "ui.promo.flags": {"uz": "Qoidabuzarlik belgilari va asoslari",
                     "ru": "Признаки нарушения и их основания",
                     "en": "Signs of a violation and evidence"},
    "ui.promo.no_flags": {"uz": "Qoidalar bo'yicha belgilar yo'q.",
                        "ru": "Признаков по правилам нет.",
                        "en": "No rule signs."},
    "ui.promo.points": {"uz": "+{n} ball", "ru": "+{n} баллов", "en": "+{n} points"},
    "ui.promo.ev_receipts": {"uz": "Chek kunlari", "ru": "Дни чеков", "en": "Receipt days"},
    "ui.promo.ev_einvoices": {"uz": "E-fakturalar", "ru": "ЭСФ", "en": "E-invoices"},
    "ui.promo.evidence": {"uz": "Belgilarga asos bo'lgan hujjatlar",
                        "ru": "Документы, на которых основаны признаки",
                        "en": "Documents behind the signs"},
    "ui.promo.alert": {"uz": "Ogohlantirish", "ru": "Оповещение", "en": "Alert"},
    "ui.promo.no_alert": {"uz": "Bu aksiya uchun ogohlantirish yo'q.",
                        "ru": "По этой акции оповещения нет.",
                        "en": "No alert for this promotion."},
    "ui.promo.receipt_example": {"uz": "Chek namunasi", "ru": "Пример чека", "en": "Example receipt"},
    "ui.promo.legal_basis": {"uz": "Huquqiy asos", "ru": "Правовая основа", "en": "Legal basis"},
    "ui.chart.title": {"uz": "Narxlar: do'kon, eski narx, xarid narxi, 30 kunlik minimum",
                     "ru": "Цены: магазин, старая цена, закупочная цена, минимум за 30 дней",
                     "en": "Prices: shop, old price, purchase cost, 30-day minimum"},
    "ui.chart.promo_period": {"uz": "Aksiya davri", "ru": "Период акции", "en": "Promotion period"},
    "ui.chart.promo_day": {"uz": "aksiya kuni", "ru": "день акции", "en": "promotion day"},
    "ui.chart.aria": {"uz": "Aksiya atrofidagi kunlik narxlar grafigi",
                    "ru": "График дневных цен вокруг акции",
                    "en": "Daily prices around the promotion"},
    "ui.chart.min30_label": {"uz": "30 kunlik minimum {v}", "ru": "минимум за 30 дней {v}", "en": "30-day minimum {v}"},
    "ui.chart.vat_note": {"uz": "Xarid narxi e-fakturalardan (QQSsiz), do'kon narxi cheklardan (QQS bilan).",
                        "ru": "Закупочная цена — из ЭСФ (без НДС), цена магазина — из чеков (с НДС).",
                        "en": "Purchase cost from e-invoices (excl. VAT); shop price from receipts (incl. VAT)."},
    "ui.chain.title": {"uz": "Ta'minot zanjiri", "ru": "Цепочка поставок", "en": "Supply chain"},
    "ui.chain.invoice_price": {"uz": "e-faktura narxi (QQSsiz, mediana)",
                             "ru": "цена в ЭСФ (без НДС, медиана)",
                             "en": "e-invoice price (excl. VAT, median)"},
    "ui.chain.shelf_price": {"uz": "odatiy chakana narx (QQS bilan)",
                           "ru": "обычная розничная цена (с НДС)",
                           "en": "regular shelf price (incl. VAT)"},
    "ui.chain.markup": {"uz": "ustama {pct}%", "ru": "наценка {pct}%", "en": "markup {pct}%"},
    "ui.chain.no_markup": {"uz": "ustama: ma'lumot yo'q", "ru": "наценка: нет данных", "en": "markup: no data"},
    "ui.chain.no_paths": {"uz": "Bu mahsulot uchun e-fakturalar zanjiri yo'q.",
                        "ru": "Для этого товара нет цепочки ЭСФ.",
                        "en": "No e-invoice chain for this product."},
    "ui.chain.highlight": {"uz": "Ko'k ramka — tanlangan aksiya do'koniga boradigan yo'l.",
                         "ru": "Синяя рамка — путь до магазина выбранной акции.",
                         "en": "Blue frame: the path to the shop of the selected promotion."},
    "ui.me.trust": {"uz": "Sizning ishonchlilik reytingingiz", "ru": "Ваш рейтинг доверия", "en": "Your trust score"},
    "ui.me.lowered_by": {"uz": "Reytingingizni nima pasaytirdi",
                       "ru": "Что снизило ваш рейтинг",
                       "en": "What lowered your score"},
    "ui.me.not_sent": {"uz": "Qo'mita ko'rib chiqmoqda",
                     "ru": "На рассмотрении Комитета",
                     "en": "Under review by the Committee"},
    "ui.me.alerts": {"uz": "Qo'mitadan kelgan ogohlantirishlar",
                   "ru": "Оповещения от Комитета",
                   "en": "Alerts from the Committee"},
    "ui.me.alerts_sub": {"uz": "Javobingiz kutilmoqda: {waiting}, muddati o'tgan: {late}",
                       "ru": "Ждут вашего ответа: {waiting}, срок истёк: {late}",
                       "en": "Awaiting your response: {waiting}, deadline passed: {late}"},
    "ui.me.no_alerts": {"uz": "Qo'mita sizga hali ogohlantirish yubormagan.",
                      "ru": "Комитет ещё не направлял вам оповещений.",
                      "en": "The Committee has not sent you any alerts yet."},
    "ui.me.respond_label": {"uz": "Javobingiz: narxlar tarixi, hujjatlar, tushuntirish",
                          "ru": "Ваш ответ: история цен, документы, пояснение",
                          "en": "Your response: price history, documents, explanation"},
    "ui.me.history": {"uz": "Tarix", "ru": "История", "en": "History"},
    "ui.me.by.system": {"uz": "tizim", "ru": "система", "en": "system"},
    "ui.me.by.committee": {"uz": "Qo'mita", "ru": "Комитет", "en": "Committee"},
    "ui.me.by.business": {"uz": "korxona", "ru": "организация", "en": "business"},
    "ui.cust.title": {"uz": "Chekdagi chegirmani tekshirish",
                    "ru": "Проверить скидку в чеке",
                    "en": "Check a discount on a receipt"},
    "ui.cust.intro": {"uz": "Chek ID raqamini kiriting (chekdagi QR-koddan). E'lon qilingan chegirma oldingi 30 "
                           "kundagi eng past narx bilan solishtiriladi.",
                    "ru": "Введите ID чека (из QR-кода на чеке). Заявленная скидка сравнивается с минимальной ценой "
                           "за предыдущие 30 дней.",
                    "en": "Enter the receipt ID (from the QR code on the receipt). The stated discount is compared "
                           "with the lowest price of the previous 30 days."},
    "ui.cust.placeholder": {"uz": "R-STIR-yyyymmdd-MXIK", "ru": "R-ИНН-ггггммдд-ИКПУ", "en": "R-STIR-yyyymmdd-MXIK"},
    "ui.cust.check": {"uz": "Tekshirish", "ru": "Проверить", "en": "Check"},
    "ui.cust.examples": {"uz": "Namunalar:", "ru": "Примеры:", "en": "Examples:"},
    "ui.cust.seller": {"uz": "Sotuvchi", "ru": "Продавец", "en": "Seller"},
    "ui.cust.advice": {"uz": "Nima qilish mumkin", "ru": "Что можно сделать", "en": "What you can do"},
}

FLAG_KINDS = ("old_above_min30", "old_never_charged", "impossible_markup", "pump", "endless", "label_gap",
              "no_saving", "above_fair_price")
TRUST_LEVELS = ("high", "medium", "low", "very_low", "not_assessed")
ALERT_STATUSES = ("new", "sent_to_business", "business_responded", "closed", "escalated")
ALERT_KINDS = ("promotion", "trust", "review")
THRESHOLD_BANDS = ("warning", "inspection", "serious_case")
ALERT_ERRORS = ("unknown_id", "bad_status", "committee_only", "empty_response", "deadline_not_passed")
ALERT_ACTIONS = ("send", "respond", "close", "escalate")
BUSINESS_ROLES = ("manufacturer", "wholesaler", "retailer")
CHART_SERIES = ("own_price", "old_price", "market_median", "purchase_cost", "min30")
RECEIPT_VERDICTS = ("no_discount", "ok", "signs")
RECEIPT_ADVICE = ("ask_records", "keep", "report")
MODEL_SETS = ("test", "test_clean", "demo")
MODEL_METHODS = ("rules", "rules_fair", "model", "combined_max", "combined")
API_ERRORS = ("data_missing", "data_error", "login_required", "unknown_role", "stir_required", "unknown_business",
              "committee_required", "business_required", "unknown_promotion", "unknown_product", "unknown_receipt",
              "no_models", "bad_request", "not_found", "method_not_allowed")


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
                                           *(f"threshold.{b}" for b in THRESHOLD_BANDS),
                                           *(f"alert.error.{c}" for c in ALERT_ERRORS),
                                           *(f"alert.action.{a}" for a in ALERT_ACTIONS),
                                           *(f"role.{r}" for r in BUSINESS_ROLES),
                                           *(f"series.{s}" for s in CHART_SERIES),
                                           *(f"receipt.verdict.{v}" for v in RECEIPT_VERDICTS),
                                           *(f"receipt.advice.{a}" for a in RECEIPT_ADVICE),
                                           *(f"models.set.{s}" for s in MODEL_SETS),
                                           *(f"models.method.{m}" for m in MODEL_METHODS),
                                           *(f"api.error.{c}" for c in API_ERRORS)) if k not in TEXTS]
    return problems
