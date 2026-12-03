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
    "flag.restricted_goods.title": {"uz": "Alkogol yoki tamaki mahsulotiga chegirma",
                                    "ru": "Скидка на алкоголь или табак",
                                    "en": "Discount on alcohol or tobacco"},
    "flag.restricted_goods.detail": {
        "uz": "Alkogol yoki tamaki mahsuloti chegirma bilan sotilgan ({old_price} → {sale_price} so'm). Bunday "
              "mahsulotlarga rag'batlantiruvchi aksiya va chegirmalar qo'llash taqiqlangan.",
        "ru": "Алкоголь или табак продавался со скидкой ({old_price} → {sale_price} сум). Стимулирующие акции и "
              "скидки на такие товары запрещены.",
        "en": "Alcohol or tobacco was sold at a discount ({old_price} → {sale_price} so'm). Promotions and discounts "
              "on these goods are prohibited."},
    "flag.foreign_currency.title": {"uz": "Narx chet el valyutasida e'lon qilingan",
                                    "ru": "Цена объявлена в иностранной валюте",
                                    "en": "Price announced in a foreign currency"},
    "flag.foreign_currency.detail": {
        "uz": "Aksiya e'lonida ({channel}) narx {currency} da ko'rsatilgan: {claimed_old} → {claimed_new}. Reklamada "
              "narxlarni chet el valyutasida ko'rsatish taqiqlanadi.",
        "ru": "В объявлении об акции ({channel}) цена указана в {currency}: {claimed_old} → {claimed_new}. В рекламе "
              "запрещено указывать цены в иностранной валюте.",
        "en": "The announcement ({channel}) shows the price in {currency}: {claimed_old} → {claimed_new}. Advertising "
              "must not show prices in a foreign currency."},
    "legal_status.violation": {"uz": "Qoidabuzarlik belgilari", "ru": "Признаки нарушения",
                               "en": "Signs of a violation"},
    "letter.warning": {
        "uz": "Kimga: {business}\n\nOGOHLANTIRISH (qoidabuzarlik belgilari)\n\nRaqobat qo'mitasi tomonidan \"{product}\" "
              "mahsuloti bo'yicha {start} dan boshlangan aksiyada quyidagi belgilar aniqlandi ({status}):\n{reasons}\n\n"
              "Huquqiy asos:\n{citations}\n\nIltimos, {days} kun ichida tushuntirish va oxirgi 30 kunlik narxlar yozuvini "
              "taqdim eting yoki narx yorlig'ini tuzating. Ushbu xat qoidabuzarlik isbotlangani haqidagi xulosa emas; "
              "javobingiz inspektor tomonidan ko'rib chiqiladi.",
        "ru": "Кому: {business}\n\nПРЕДУПРЕЖДЕНИЕ (признаки нарушения)\n\nКомитет по конкуренции выявил в акции на "
              "\"{product}\" с {start} следующие признаки ({status}):\n{reasons}\n\nПравовая основа:\n{citations}\n\n"
              "Просим в течение {days} дней представить пояснения и запись цен за последние 30 дней либо исправить "
              "ценник. Это письмо не является выводом о доказанном нарушении; ваш ответ рассмотрит инспектор.",
        "en": "To: {business}\n\nWARNING (signs of a violation)\n\nThe Competition Committee found the following signs in "
              "the promotion of \"{product}\" starting {start} ({status}):\n{reasons}\n\nLegal basis:\n{citations}\n\n"
              "Please provide an explanation and your 30-day price record within {days} days, or correct the price tag. "
              "This letter is not a finding that a violation is proven; an inspector will review your answer."},
    "legal_status.minor_deviation": {
        "uz": "Kichik og'ish: eski narx 30 kunlik eng past narxdan 5% gacha yuqori (qisqa narx pasayishi bo'lishi mumkin)",
        "ru": "Незначительное отклонение: старая цена до 5% выше минимальной за 30 дней (возможно, короткое снижение)",
        "en": "Minor deviation: old price up to 5% above the 30-day lowest (possibly a short price dip)"},
    "legal_status.suspected": {"uz": "Narxni sun'iy oshirish shubhasi (inspektor qaror qiladi)",
                               "ru": "Подозрение на искусственное повышение цены (решает инспектор)",
                               "en": "Suspected artificial price rise (the inspector decides)"},
    "legal_status.insufficient_data": {"uz": "Ma'lumot yetarli emas: 30 kunlik narxlar yozuvini so'rash kerak",
                                       "ru": "Недостаточно данных: нужно запросить запись цен за 30 дней",
                                       "en": "Not enough data: request the 30-day price record"},
    "legal_status.no_violation_found": {"uz": "Qoidabuzarlik belgilari topilmadi",
                                        "ru": "Признаков нарушения не найдено",
                                        "en": "No signs of a violation found"},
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
    # design refresh (static/index.html): header buttons, ribbon, case card facts, chart units
    "ui.theme.to_dark": {"uz": "Tungi rejim", "ru": "Тёмная тема", "en": "Dark mode"},
    "ui.theme.to_light": {"uz": "Kunduzgi rejim", "ru": "Светлая тема", "en": "Light mode"},
    "ui.bell": {"uz": "Ogohlantirishlar", "ru": "Уведомления", "en": "Alerts"},
    "ui.demo": {"uz": "Demo", "ru": "Демо", "en": "Demo"},
    "ui.fact.claimed": {"uz": "Ko'rsatilgan eski narx", "ru": "Заявленная старая цена", "en": "Claimed old price"},
    "ui.fact.min30": {"uz": "30 kunlik eng past narx", "ru": "Минимум за 30 дней", "en": "30-day lowest price"},
    "ui.fact.promo": {"uz": "Aksiya narxi", "ru": "Цена по акции", "en": "Promo price"},
    "ui.fact.real": {"uz": "Haqiqiy o'zgarish", "ru": "Реальное изменение", "en": "Real change"},
    "ui.fact.rise": {"uz": "Narx oshgan", "ru": "Цена выросла", "en": "Price rose"},
    "ui.legal.summary": {"uz": "qisqacha mazmun, rasmiy matn emas", "ru": "краткое изложение, не официальный текст",
                         "en": "summary, not the official text"},
    "ui.ai_notice": {"uz": "AI faqat tavsiya beradi; ogohlantirish faqat inspektor tasdiqlagandan keyin yuboriladi "
                           "(O'RQ-1115, 7-1-modda).",
                     "ru": "ИИ только рекомендует; предупреждение отправляется только после одобрения инспектора "
                           "(ЗРУ-1115, ст. 7-1).",
                     "en": "AI only recommends; a warning is sent only after inspector approval (ZRU-1115, Art. 7-1)."},
    "ui.unit.mln": {"uz": "mln", "ru": "млн", "en": "mln"},
    "ui.unit.k": {"uz": "ming", "ru": "тыс.", "en": "k"},
    "ui.chart.keys": {"uz": "Klaviatura: grafikni tanlang, ← → kunma-kun, PgUp/PgDn haftama-hafta, Esc yopadi.",
                      "ru": "Клавиатура: выберите график, ← → по дням, PgUp/PgDn по неделям, Esc закрывает.",
                      "en": "Keyboard: focus the chart, ← → by day, PgUp/PgDn by week, Esc closes."},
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
              "no_saving", "above_fair_price", "restricted_goods", "foreign_currency")
LEGAL_STATUSES = ("violation", "minor_deviation", "suspected", "insufficient_data", "no_violation_found")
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
                                           *(f"api.error.{c}" for c in API_ERRORS),
                                           *(f"legal_status.{s}" for s in LEGAL_STATUSES)) if k not in TEXTS]
    return problems


# ---------------------------------------------------------------- platform app (platform_app.py, static/platform.html)
def _p(uz: str, ru: str, en: str) -> dict:
    return {"uz": uz, "ru": ru, "en": en}


PLATFORM_TEXTS = {
    "p.tagline": _p("Soxta chegirmalarni aniqlash platformasi · Raqobat qo'mitasi", "Платформа выявления фиктивных скидок · Комитет по конкуренции", "Fake-discount detection platform · Competition Committee"),
    "p.banner": _p("DEMO: barcha ma'lumotlar simulyatsiya qilingan, korxonalar uydirma \"(demo)\". OneID orqali kirish — MAKET (haqiqiy kirish davlat kelishuvini talab qiladi). AI qaror qabul qilmaydi: har bir holatni inspektor tasdiqlaydi.",
                   "ДЕМО: все данные смоделированы, компании вымышленные \"(demo)\". Вход через OneID — МАКЕТ (настоящий вход требует соглашения с государством). ИИ не принимает решений: каждое дело утверждает инспектор.",
                   "DEMO: all data is simulated, businesses are fictional \"(demo)\". OneID login is a MOCK (real access needs a government agreement). The AI never decides: an inspector approves every case."),
    "p.login": _p("Kirish", "Войти", "Log in"), "p.logout": _p("Chiqish", "Выйти", "Log out"),
    "p.role.inspector": _p("Inspektor", "Инспектор", "Inspector"), "p.role.supervisor": _p("Nazoratchi", "Руководитель", "Supervisor"),
    "p.role.business": _p("Tadbirkor", "Предприниматель", "Business"), "p.role.consumer": _p("Iste'molchi", "Потребитель", "Consumer"),
    "p.nav.dashboard": _p("Boshqaruv paneli", "Панель", "Dashboard"), "p.nav.queue": _p("Holatlar navbati", "Очередь дел", "Case queue"),
    "p.nav.escalations": _p("Eskalatsiyalar", "Эскалации", "Escalations"), "p.nav.team": _p("Jamoa", "Команда", "Team"),
    "p.nav.companies": _p("Korxonalar reytingi", "Рейтинг компаний", "Company ratings"), "p.nav.monitor": _p("Narx monitoringi", "Мониторинг цен", "Price monitoring"),
    "p.nav.announcements": _p("Aksiya e'lonlari", "Объявления об акциях", "Announcements"), "p.nav.reports": _p("Murojaatlar moderatsiyasi", "Модерация жалоб", "Report moderation"),
    "p.nav.integrations": _p("Integratsiya (soliq.uz)", "Интеграция (soliq.uz)", "Integration (soliq.uz)"), "p.nav.notifications": _p("Bildirishnomalar", "Уведомления", "Notifications"),
    "p.nav.biz": _p("Mening korxonam", "Моя компания", "My business"), "p.nav.prereg": _p("Aksiyani oldindan tekshirish", "Предпроверка акции", "Pre-register a promotion"),
    "p.nav.pricelog": _p("30 kunlik narxlar yozuvi", "Запись цен за 30 дней", "30-day price record"), "p.nav.apiconn": _p("API ulanish", "Подключение API", "API connection"),
    "p.nav.check": _p("Chekni tekshirish", "Проверить чек", "Check a receipt"), "p.nav.report": _p("Murojaat yuborish", "Подать жалобу", "Report a problem"),
    "p.nav.myreports": _p("Mening murojaatlarim", "Мои жалобы", "My reports"), "p.nav.ratings": _p("Do'konlar reytingi", "Рейтинг магазинов", "Shop ratings"),
    "p.nav.login": _p("OneID orqali kirish", "Вход через OneID", "Log in with OneID"),
    "p.oneid.mock_note": _p("Bu OneID ning MAKETI: haqiqiy tizim bilan bir xil qadamlar (tanlash → rozilik → kod → token), lekin haqiqiy shaxs ma'lumotlari ishlatilmaydi.",
                            "Это МАКЕТ OneID: те же шаги, что и в настоящей системе (выбор → согласие → код → токен), но без реальных персональных данных.",
                            "This is a MOCK of OneID: the same steps as the real system (choose → consent → code → token), without real personal data."),
    "p.oneid.step1": _p("1-qadam: hisobni tanlang (demo)", "Шаг 1: выберите учётную запись (демо)", "Step 1: choose an account (demo)"),
    "p.oneid.step2": _p("2-qadam: ma'lumotlarga ruxsat", "Шаг 2: доступ к данным", "Step 2: data access"),
    "p.oneid.consent": _p("{app} quyidagi ma'lumotlarni so'ramoqda:", "{app} запрашивает следующие данные:", "{app} requests the following data:"),
    "p.oneid.scope_name": _p("F.I.Sh.", "Ф.И.О.", "Full name"), "p.oneid.scope_pinfl": _p("JShShIR (yashirilgan)", "ПИНФЛ (скрыт)", "PINFL (masked)"),
    "p.oneid.scope_org": _p("Tashkilot STIR", "ИНН организации", "Organization TIN"), "p.oneid.scope_role": _p("Rol", "Роль", "Role"),
    "p.oneid.allow": _p("Ruxsat berish", "Разрешить", "Allow"), "p.cancel": _p("Bekor qilish", "Отмена", "Cancel"),
    "p.oneid.steps_note": _p("Keyin: avtorizatsiya kodi → kirish tokeni (Bearer). Haqiqiy ulanish uchun id.egov.uz bilan kelishuv kerak.",
                             "Далее: код авторизации → токен доступа (Bearer). Для настоящего подключения нужно соглашение с id.egov.uz.",
                             "Next: authorization code → access token (Bearer). A real connection needs an agreement with id.egov.uz."),
    "p.oneid.welcome": _p("Xush kelibsiz, {name}", "Добро пожаловать, {name}", "Welcome, {name}"),
    "p.dash.sub": _p("Bugungi sana (demo): {today}. Oxirgi 12 oy.", "Сегодня (демо): {today}. Последние 12 месяцев.", "Today (demo): {today}. Last 12 months."),
    "p.dash.analysed": _p("Tahlil qilingan aksiyalar", "Проанализировано акций", "Promotions analysed"), "p.dash.cases": _p("Holatlar", "Дела", "Cases"),
    "p.dash.new": _p("Yangi (ko'rib chiqilmagan)", "Новые (не рассмотрены)", "New (not reviewed)"), "p.dash.confirmed": _p("Tasdiqlangan (12 oy)", "Подтверждено (12 мес.)", "Confirmed (12 months)"),
    "p.dash.rejected": _p("Rad etilgan", "Отклонено", "Rejected"), "p.dash.corrected": _p("Ogohlantirishdan keyin tuzatilgan", "Исправлено после предупреждения", "Corrected after a warning"),
    "p.dash.days_correct": _p("Tuzatishgacha o'rtacha kun", "Среднее дней до исправления", "Average days to correct"),
    "p.dash.labels": _p("Inspektor qarorlari (o'qitish uchun)", "Решения инспекторов (для обучения)", "Inspector decisions (training labels)"),
    "p.dash.by_month": _p("Tasdiqlangan holatlar oylar bo'yicha", "Подтверждённые дела по месяцам", "Confirmed cases by month"),
    "p.dash.by_kind": _p("Qoidabuzarlik belgilari turi bo'yicha", "Признаки нарушения по типам", "Signs of violation by type"),
    "p.dash.statuses": _p("Holat statuslari", "Статусы дел", "Case statuses"), "p.dash.colours": _p("Korxonalar rang reytingi", "Цветовой рейтинг компаний", "Company colour rating"),
    "p.dash.top": _p("Eng ko'p tasdiqlangan holatlar (100 aksiyaga)", "Больше всего подтверждённых дел (на 100 акций)", "Most confirmed cases (per 100 promotions)"),
    "p.rating.explain": _p("Reyting: oxirgi 12 oyda har 100 aksiyaga tasdiqlangan qoidabuzarliklar (yashil < 2, sariq < 8, qizil ≥ 8; 5 tadan kam aksiya — kulrang). Yonida soni bo'yicha qoida (1–5 yashil, 6–9 sariq, 10+ qizil). Faqat inspektor tasdiqlagan holatlar hisoblanadi.",
                            "Рейтинг: подтверждённые нарушения на 100 акций за 12 месяцев (зелёный < 2, жёлтый < 8, красный ≥ 8; меньше 5 акций — серый). Рядом — правило по количеству (1–5 зелёный, 6–9 жёлтый, 10+ красный). Учитываются только дела, утверждённые инспектором.",
                            "Rating: confirmed violations per 100 promotions over 12 months (green < 2, yellow < 8, red ≥ 8; fewer than 5 promotions: grey). Next to it, the count rule (1–5 green, 6–9 yellow, 10+ red). Only inspector-approved cases count."),
    "p.colour.green": _p("Yashil", "Зелёный", "Green"), "p.colour.yellow": _p("Sariq", "Жёлтый", "Yellow"), "p.colour.red": _p("Qizil", "Красный", "Red"),
    "p.colour.grey": _p("Ma'lumot kam", "Мало данных", "Too few promotions"),
    "p.col.company": _p("Korxona", "Компания", "Business"), "p.col.rating": _p("Reyting", "Рейтинг", "Rating"), "p.col.promos": _p("Aksiyalar (12 oy)", "Акции (12 мес.)", "Promotions (12 m)"),
    "p.col.confirmed": _p("Tasdiqlangan", "Подтверждено", "Confirmed"), "p.col.rate": _p("100 aksiyaga", "На 100 акций", "Per 100 promotions"),
    "p.col.by_count": _p("Soni bo'yicha", "По количеству", "By count"), "p.col.open": _p("Ochiq", "Открыто", "Open"),
    "p.col.days_correct": _p("Tuzatish (kun)", "Исправление (дней)", "Days to correct"), "p.col.repeat": _p("Takroriy", "Повторно", "Repeat"),
    "p.col.priority": _p("Ustuvorlik", "Приоритет", "Priority"), "p.col.product": _p("Mahsulot", "Товар", "Product"), "p.col.period": _p("Davr", "Период", "Period"),
    "p.col.old_new": _p("Eski → yangi narx", "Старая → новая цена", "Old → new price"), "p.col.legal": _p("Huquqiy tekshiruv", "Правовая проверка", "Legal check"),
    "p.col.ai": _p("AI baholash", "Оценка ИИ", "AI estimate"), "p.col.status": _p("Status", "Статус", "Status"),
    "p.yes": _p("Ha", "Да", "Yes"), "p.no": _p("Yo'q", "Нет", "No"), "p.all": _p("hammasi", "все", "all"), "p.search": _p("Qidirish…", "Поиск…", "Search…"),
    "p.filter.status": _p("Status", "Статус", "Status"), "p.filter.priority": _p("Ustuvorlik", "Приоритет", "Priority"), "p.filter.legal": _p("Huquqiy", "Правовой", "Legal"),
    "p.queue.sub": _p("AI va qoidalar topgan holatlar. Har birini inspektor tasdiqlaydi yoki rad etadi; ogohlantirish faqat tasdiqdan keyin yuboriladi.",
                      "Дела, найденные правилами и ИИ. Каждое утверждает или отклоняет инспектор; предупреждение уходит только после утверждения.",
                      "Cases found by the rules and the AI. An inspector approves or rejects each one; a warning goes out only after approval."),
    "p.queue.mine": _p("Faqat mening hududim", "Только мой регион", "Only my region"), "p.export": _p("CSV yuklab olish", "Скачать CSV", "Download CSV"),
    "p.found": _p("{n} ta holat", "{n} дел", "{n} cases"), "p.model_only": _p("faqat AI signali", "только сигнал ИИ", "AI signal only"),
    "p.priority.high": _p("Yuqori", "Высокий", "High"), "p.priority.medium": _p("O'rta", "Средний", "Medium"), "p.priority.low": _p("Past", "Низкий", "Low"),
    "p.status.detected": _p("Yangi", "Новое", "New"), "p.status.rejected": _p("Rad etilgan", "Отклонено", "Rejected"),
    "p.status.warning_sent": _p("Ogohlantirish yuborilgan", "Предупреждение отправлено", "Warning sent"), "p.status.responded": _p("Javob berilgan", "Получен ответ", "Business responded"),
    "p.status.corrected": _p("Tuzatilgan", "Исправлено", "Corrected"), "p.status.escalated": _p("Eskalatsiya", "Эскалация", "Escalated"),
    "p.status.closed": _p("Yopilgan", "Закрыто", "Closed"), "p.status.records_requested": _p("Yozuv so'ralgan (187-23)", "Запрошена запись (187-23)", "Records requested (187-23)"),
    "p.back": _p("Orqaga", "Назад", "Back"), "p.f.period": _p("Aksiya davri", "Период акции", "Promotion period"), "p.f.old": _p("Eski narx", "Старая цена", "Old price"),
    "p.f.sale": _p("Aksiya narxi", "Цена по акции", "Sale price"), "p.f.min30": _p("30 kunlik eng past narx", "Минимальная цена за 30 дней", "Lowest price, 30 days"),
    "p.f.real_old": _p("Eski narxga nisbatan", "К старой цене", "vs old price"), "p.f.real_min30": _p("Haqiqiy chegirma (30 kunlikka)", "Реальная скидка (к 30 дням)", "Real discount (vs 30 days)"),
    "p.f.coverage": _p("Chekli kunlar", "Дни с чеками", "Days with receipts"),
    "p.case.signs": _p("Qoidabuzarlik belgilari va dalillar", "Признаки нарушения и доказательства", "Signs and evidence"),
    "p.role_violation": _p("qoidabuzarlik", "нарушение", "violation"), "p.role_evidence": _p("qo'shimcha dalil", "доп. доказательство", "supporting evidence"),
    "p.ev.receipts": _p("Cheklar", "Чеки", "Receipts"), "p.ev.invoices": _p("E-fakturalar", "Э-счета-фактуры", "E-invoices"),
    "p.case.no_rule": _p("Qoidalar belgisi yo'q (faqat AI signali).", "Признаков по правилам нет (только сигнал ИИ).", "No rule signs (AI signal only)."),
    "p.case.ai": _p("AI baholashi: narx manipulyatsiyasi ehtimoli", "Оценка ИИ: вероятность манипуляции ценой", "AI estimate: probability of price manipulation"),
    "p.ai_not_decide": _p("AI qaror qabul qilmaydi", "ИИ не решает", "AI does not decide"),
    "p.case.ai_explain": _p("Eng katta ta'sir qilgan omillar (SHAP). Bu faqat inspektor uchun yordam; tadbirkorga ko'rsatilmaydi.",
                            "Факторы с наибольшим вкладом (SHAP). Только подсказка инспектору; предпринимателю не показывается.",
                            "Factors with the largest contribution (SHAP). A hint for the inspector only; not shown to the business."),
    "p.case.announcement": _p("Aksiya e'loni", "Объявление об акции", "Announcement"),
    "p.case.chart": _p("Narxlar tarixi (cheklar, e-fakturalar)", "История цен (чеки, э-счета)", "Price history (receipts, e-invoices)"),
    "p.chart.own": _p("Do'kon narxi", "Цена магазина", "Shop price"), "p.chart.old": _p("Ko'rsatilgan eski narx", "Указанная старая цена", "Shown old price"),
    "p.chart.min30": _p("30 kunlik minimum", "Минимум за 30 дней", "30-day lowest"), "p.chart.market": _p("Boshqa do'konlar (mediana)", "Другие магазины (медиана)", "Other shops (median)"),
    "p.chart.cost": _p("Xarid narxi (+QQS)", "Закупочная цена (+НДС)", "Purchase cost (+VAT)"),
    "p.case.actions": _p("Inspektor qarori", "Решение инспектора", "Inspector decision"), "p.case.no_actions": _p("Bu statusda amal yo'q.", "Для этого статуса нет действий.", "No actions in this status."),
    "p.note": _p("Izoh (rad etishda majburiy)", "Комментарий (обязателен при отклонении)", "Note (required to reject)"),
    "p.note_ph": _p("Sabab, tekshiruv natijasi…", "Причина, результат проверки…", "Reason, what was checked…"),
    "p.case.letter_sent": _p("Yuborilgan ogohlantirish", "Отправленное предупреждение", "Warning sent"), "p.case.response": _p("Tadbirkor javobi", "Ответ предпринимателя", "Business response"),
    "p.case.deadline": _p("Javob muddati", "Срок ответа", "Response deadline"), "p.case.history": _p("Tarix", "История", "History"),
    "p.case.no_history": _p("Hali amal yo'q.", "Действий пока нет.", "No actions yet."), "p.simulated": _p("simulyatsiya", "симуляция", "simulated history"),
    "p.act.approve": _p("Tasdiqlash va ogohlantirish", "Утвердить и предупредить", "Approve & send warning"), "p.act.reject": _p("Rad etish", "Отклонить", "Reject"),
    "p.act.request_records": _p("30 kunlik yozuvni so'rash", "Запросить запись за 30 дней", "Request 30-day record"),
    "p.act.confirm_correction": _p("Tuzatishni tasdiqlash", "Подтвердить исправление", "Confirm correction"), "p.act.escalate": _p("Eskalatsiya qilish", "Эскалировать", "Escalate"),
    "p.act.close": _p("Yopish", "Закрыть", "Close"), "p.act.refer": _p("Ma'muriy ishga yuborish", "Передать в адм. производство", "Refer for an administrative case"),
    "p.act.respond": _p("Tadbirkor javobi", "Ответ предпринимателя", "Business response"),
    "p.letter.title": _p("Ogohlantirish xati (tahrirlash mumkin)", "Письмо-предупреждение (можно редактировать)", "Warning letter (editable)"),
    "p.letter.note": _p("Manba: {source}. Iqtiboslar lex.uz matnida so'zma-so'z tekshirildi: {guard}.", "Источник: {source}. Цитаты дословно проверены по тексту lex.uz: {guard}.", "Source: {source}. Quotes checked word for word against lex.uz text: {guard}."),
    "p.letter.cites": _p("Huquqiy asos (so'zma-so'z)", "Правовая основа (дословно)", "Legal basis (verbatim)"),
    "p.letter.send": _p("Tasdiqlash va yuborish", "Утвердить и отправить", "Approve and send"), "p.letter.sent": _p("Ogohlantirish yuborildi", "Предупреждение отправлено", "Warning sent"),
    "p.done": _p("Bajarildi", "Готово", "Done"), "p.open": _p("Ochish", "Открыть", "Open"), "p.none": _p("Hozircha yo'q.", "Пока нет.", "None yet."),
    "p.no_data": _p("Ma'lumot yo'q", "Нет данных", "No data"), "p.ok": _p("muammo yo'q", "без замечаний", "no issues"), "p.problems": _p("muammolar bor", "есть замечания", "issues found"),
    "p.same_product": _p("bir mahsulotda", "по одному товару", "same product"),
    "p.size.small": _p("kichik do'kon", "малый магазин", "small shop"), "p.size.medium": _p("o'rta", "средний", "medium"), "p.size.chain": _p("savdo tarmog'i", "торговая сеть", "chain"),
    "p.type.electronics": _p("elektronika", "электроника", "electronics"), "p.type.grocery": _p("oziq-ovqat", "продукты", "grocery"), "p.type.hyper": _p("gipermarket", "гипермаркет", "hypermarket"),
    "p.company.cases": _p("Holatlar", "Дела", "Cases"), "p.company.reports": _p("Iste'molchi murojaatlari (moderatsiyadan o'tgan)", "Жалобы потребителей (после модерации)", "Consumer reports (moderated)"),
    "p.company.integrations": _p("Ma'lumot manbalari", "Источники данных", "Data sources"), "p.company.no_api": _p("API ulanmagan (soliq.uz cheklari va e-fakturalari ishlatiladi).", "API не подключён (используются чеки и э-счета soliq.uz).", "No API connected (soliq.uz receipts and e-invoices are used)."),
    "p.monitor.title": _p("Narx monitoringi", "Мониторинг цен", "Price monitoring"),
    "p.monitor.sub": _p("Do'kon narxi, ko'rsatilgan eski narx, 30 kunlik minimum, boshqa do'konlar va xarid narxi — fiskal cheklar va e-fakturalardan.", "Цена магазина, указанная старая цена, минимум за 30 дней, другие магазины и закупочная цена — из фискальных чеков и э-счетов.", "Shop price, shown old price, 30-day lowest, other shops and purchase cost — from fiscal receipts and e-invoices."),
    "p.team.sub": _p("Inspektorlar ish yuklamasi va qaror tezligi.", "Нагрузка инспекторов и скорость решений.", "Inspector workload and decision speed."),
    "p.team.inspector": _p("Inspektor", "Инспектор", "Inspector"), "p.team.regions": _p("Hududlar", "Регионы", "Regions"), "p.team.decided": _p("Qaror qilingan", "Решено", "Decided"),
    "p.team.approve_rate": _p("Tasdiqlash ulushi", "Доля утверждений", "Approval rate"), "p.team.days": _p("Qarorgacha kun", "Дней до решения", "Days to decision"),
    "p.team.reset": _p("Demo holatini tiklash", "Сбросить демо", "Reset the demo"), "p.team.reset_note": _p("Ilovadagi barcha amallar o'chiriladi va simulyatsiya tarixi qayta yaratiladi.", "Все действия в приложении удаляются, история симуляции создаётся заново.", "All actions taken in the app are removed and the simulated history is recreated."),
    "p.ann.sub": _p("Saytlar, Telegram, narx yorliqlari va oldindan ro'yxatdan o'tgan aksiyalar. AI e'lonni o'qiydi (qaror qilmaydi).", "Сайты, Telegram, ценники и предрегистрация. ИИ читает объявление (не решает).", "Websites, Telegram, price tags and pre-registrations. The AI reads the announcement (it does not decide)."),
    "p.ann.read_post": _p("E'lonni o'qish", "Прочитать объявление", "Read a post"), "p.ann.paste": _p("Telegram yoki sayt matnini qo'ying…", "Вставьте текст из Telegram или с сайта…", "Paste a Telegram or website post…"),
    "p.ann.post_date": _p("E'lon sanasi", "Дата публикации", "Post date"), "p.ann.read": _p("O'qish", "Прочитать", "Read"),
    "p.ann.photo": _p("Narx yorlig'i surati", "Фото ценника", "Price-tag photo"), "p.ann.no_llm": _p("Suratni o'qish uchun Claude API kaliti kerak; murojaat sifatida yuboring — inspektor qo'lda ko'radi.", "Для чтения фото нужен ключ Claude API; отправьте как жалобу — инспектор посмотрит вручную.", "Reading photos needs a Claude API key; submit it as a report — an inspector reviews it manually."),
    "p.ann.list": _p("So'nggi e'lonlar", "Последние объявления", "Latest announcements"), "p.ann.channel": _p("Kanal", "Канал", "Channel"), "p.ann.text": _p("Matn", "Текст", "Text"),
    "p.ann.case": _p("Holat", "Дело", "Case"), "p.ann.matches": _p("MXIK bo'yicha mos mahsulotlar", "Совпадения по МХИК", "Matching products (MXIK)"),
    "p.ch.website": _p("sayt", "сайт", "website"), "p.ch.telegram": _p("Telegram", "Telegram", "Telegram"), "p.ch.price_tag": _p("narx yorlig'i", "ценник", "price tag"),
    "p.ch.pre_registration": _p("oldindan ro'yxat", "предрегистрация", "pre-registered"),
    "p.field.product": _p("Mahsulot", "Товар", "Product"), "p.field.old_price": _p("Eski narx", "Старая цена", "Old price"), "p.field.new_price": _p("Yangi narx", "Новая цена", "New price"),
    "p.field.discount_pct": _p("Chegirma %", "Скидка %", "Discount %"), "p.field.discount_upto": _p("\"…gacha\"", "\"до …\"", "\"up to\""), "p.field.discount_amount": _p("Chegirma summasi", "Сумма скидки", "Discount amount"),
    "p.field.currency": _p("Valyuta", "Валюта", "Currency"), "p.field.start_date": _p("Boshlanishi", "Начало", "Start"), "p.field.end_date": _p("Tugashi", "Конец", "End"), "p.field.source": _p("O'qigan", "Прочитано", "Read by"),
    "p.rep.mod_sub": _p("Iste'molchi murojaatlari faqat moderatsiyadan keyin ko'rsatiladi.", "Жалобы потребителей показываются только после модерации.", "Consumer reports are shown only after moderation."),
    "p.rep.pending": _p("Kutilmoqda", "На модерации", "Pending"), "p.rep.approved": _p("Tasdiqlangan", "Одобрено", "Approved"), "p.rep.rejected": _p("Rad etilgan", "Отклонено", "Rejected"), "p.rep.all": _p("Hammasi", "Все", "All"),
    "p.rep.receipt": _p("Chek raqami yoki QR havola", "Номер чека или QR-ссылка", "Receipt number or QR link"), "p.rep.photo": _p("Surat (narx yorlig'i, chek)", "Фото (ценник, чек)", "Photo (price tag, receipt)"),
    "p.rep.approve": _p("Nashr qilish", "Опубликовать", "Publish"), "p.rep.reject": _p("Rad etish", "Отклонить", "Reject"),
    "p.rep.sub": _p("Murojaat inspektor tekshiruvidan keyin e'lon qilinadi. Shaxsiy ma'lumot ko'rsatilmaydi.", "Жалоба публикуется после проверки инспектором. Персональные данные не показываются.", "Your report is published after an inspector checks it. Personal data is never shown."),
    "p.rep.text": _p("Nima bo'ldi?", "Что произошло?", "What happened?"), "p.rep.send": _p("Yuborish", "Отправить", "Send"),
    "p.rep.privacy": _p("Faqat siz yozgan matn va surat saqlanadi; ismingiz ommaga ko'rsatilmaydi.", "Сохраняются только ваш текст и фото; имя публично не показывается.", "Only your text and photo are stored; your name is not shown publicly."),
    "p.rep.sent": _p("Murojaat yuborildi, moderatsiyani kutmoqda", "Жалоба отправлена и ждёт модерации", "Report sent, waiting for moderation"),
    "p.int.sub": _p("soliq.uz MAKET ulagichi: fiskal cheklar (B2C) va e-fakturalar (B2B), haqiqiy API shaklida (sahifalash, STIR va sana filtrlari).", "МАКЕТ коннектора soliq.uz: фискальные чеки (B2C) и э-счета (B2B) в форме настоящего API (пагинация, фильтры ИНН и дат).", "MOCK soliq.uz connector: fiscal receipts (B2C) and e-invoices (B2B) in the shape of a real API (pagination, TIN and date filters)."),
    "p.int.date": _p("Sana", "Дата", "Date"), "p.int.receipts": _p("Fiskal cheklar", "Фискальные чеки", "Fiscal receipts"), "p.int.einvoices": _p("E-fakturalar", "Э-счета-фактуры", "E-invoices"),
    "p.int.hint": _p("STIR va sanani tanlang.", "Выберите ИНН и дату.", "Choose a TIN and a date."),
    "p.biz.sub": _p("Sizning reytingingiz, Qo'mita ogohlantirishlari va javoblaringiz. AI baholari sizga ko'rsatilmaydi — faqat qoidalar va dalillar.", "Ваш рейтинг, предупреждения Комитета и ваши ответы. Оценки ИИ вам не показываются — только правила и доказательства.", "Your rating, the Committee's warnings and your answers. AI estimates are not shown to you — only rules and evidence."),
    "p.biz.cases": _p("Qo'mita ogohlantirishlari", "Предупреждения Комитета", "Warnings from the Committee"), "p.biz.no_cases": _p("Ochiq ogohlantirishlar yo'q.", "Открытых предупреждений нет.", "No open warnings."),
    "p.biz.respond": _p("Javobingiz (masalan, narx yorlig'i tuzatildi, 30 kunlik yozuv ilova qilindi)", "Ваш ответ (например, ценник исправлен, приложена запись за 30 дней)", "Your answer (e.g. price tag corrected, 30-day record attached)"),
    "p.biz.send": _p("Javob yuborish", "Отправить ответ", "Send answer"),
    "p.prereg.sub": _p("Aksiyani boshlashdan oldin tekshiring: eski narx 30 kunlik eng past narxdan oshmasligi, foiz aniq, so'mda, kamida 10 kun oldin xabar.", "Проверьте акцию до запуска: старая цена не выше минимума за 30 дней, точный процент, в сумах, уведомление за 10 дней.", "Check a promotion before it starts: old price not above the 30-day lowest, exact percent, in so'm, reported 10 days ahead."),
    "p.prereg.start": _p("Boshlanish sanasi", "Дата начала", "Start date"), "p.prereg.end": _p("Tugash sanasi", "Дата окончания", "End date"),
    "p.prereg.check": _p("Tekshirish va ro'yxatdan o'tkazish", "Проверить и зарегистрировать", "Check and register"),
    "p.prereg.ok": _p("Aksiya qoidalarga mos", "Акция соответствует правилам", "The promotion meets the rules"), "p.prereg.bad": _p("Tuzatish kerak", "Нужно исправить", "Needs fixing"),
    "p.prereg.history": _p("Oldingi tekshiruvlar", "Прошлые проверки", "Previous checks"), "p.prereg.item": _p("{product}, {start} dan", "{product}, с {start}", "{product}, from {start}"),
    "p.check.days_ahead": _p("10 kun oldin xabar", "Уведомление за 10 дней", "Reported 10 days ahead"), "p.check.days_ahead.d": _p("boshlanishigacha {days} kun (kerak: {need})", "до начала {days} дн. (нужно: {need})", "{days} days before the start (need {need})"),
    "p.check.old_vs_min30": _p("Eski narx = 30 kunlik eng past narx (187-22)", "Старая цена = минимум за 30 дней (187-22)", "Old price = 30-day lowest (187-22)"),
    "p.check.old_vs_min30.d": _p("eski narx {old_price}, cheklar bo'yicha 30 kunlik minimum {min30} ({days} kun)", "старая цена {old_price}, минимум по чекам за 30 дней {min30} ({days} дн.)", "old price {old_price}, lowest in your receipts over 30 days {min30} ({days} days)"),
    "p.check.pct_exact": _p("Foiz aniq (187-25)", "Точный процент (187-25)", "Exact percent (187-25)"), "p.check.pct_exact.d": _p("e'lon {stated}%, narxlar bo'yicha {real}%", "заявлено {stated}%, по ценам {real}%", "stated {stated}%, by the prices {real}%"),
    "p.check.restricted": _p("Alkogol / tamaki emas (60-3, 60-4)", "Не алкоголь / табак (60-3, 60-4)", "Not alcohol / tobacco (60-3, 60-4)"), "p.check.restricted.d": _p("toifa: {category}", "категория: {category}", "category: {category}"),
    "p.check.currency": _p("Narx so'mda (Reklama qonuni 16-modda)", "Цена в сумах (Закон о рекламе, ст. 16)", "Price in so'm (Advertising Law art. 16)"), "p.check.currency.d": _p("matnda $ yoki USD bo'lmasligi kerak", "в тексте не должно быть $ или USD", "the text must not contain $ or USD"),
    "p.check.period": _p("Muddat ko'rsatilgan (187-26)", "Указан срок (187-26)", "Period stated (187-26)"), "p.check.period.d": _p("tugash: {end}", "окончание: {end}", "end: {end}"),
    "p.pricelog.sub": _p("30 kunlik narxlar yozuvini yuklang (CSV yoki Excel). U fiskal cheklaringiz bilan solishtiriladi. Shablon cheklaringizdan to'ldirilgan.", "Загрузите запись цен за 30 дней (CSV или Excel). Она сверяется с вашими фискальными чеками. Шаблон заполнен по вашим чекам.", "Upload your 30-day price record (CSV or Excel). It is compared with your fiscal receipts. The template is pre-filled from your receipts."),
    "p.pricelog.template": _p("Shablonni yuklab olish (cheklardan to'ldirilgan)", "Скачать шаблон (заполнен по чекам)", "Download template (pre-filled from receipts)"),
    "p.pricelog.upload": _p("Yuklash va solishtirish", "Загрузить и сверить", "Upload and compare"),
    "p.pricelog.summary": _p("{file}: {rows} qator, cheklar bilan moslik {consistency}", "{file}: {rows} строк, совпадение с чеками {consistency}", "{file}: {rows} rows, match with receipts {consistency}"),
    "p.pricelog.mismatches": _p("Cheklarga mos kelmagan qatorlar", "Строки, не совпавшие с чеками", "Rows that differ from receipts"),
    "p.pricelog.yours": _p("Sizning narx", "Ваша цена", "Your price"), "p.pricelog.fiscal": _p("Chek narxi", "Цена в чеке", "Receipt price"),
    "p.pricelog.all_ok": _p("Barcha narxlar cheklarga mos", "Все цены совпадают с чеками", "All prices match the receipts"), "p.pricelog.history": _p("Yuklangan fayllar", "Загруженные файлы", "Uploaded files"),
    "p.apiconn.sub": _p("Ixtiyoriy: do'kon tizimingizga faqat o'qish uchun API kalitini bering (narxlar, aksiyalar).", "Необязательно: дайте ключ API только для чтения к системе магазина (цены, акции).", "Optional: give a read-only API key to your shop system (prices, promotions)."),
    "p.apiconn.url": _p("API manzili (https://…)", "Адрес API (https://…)", "API address (https://…)"), "p.apiconn.key": _p("Faqat o'qish kaliti", "Ключ только для чтения", "Read-only key"),
    "p.apiconn.connect": _p("Ulash", "Подключить", "Connect"), "p.apiconn.note": _p("MAKET: so'rov yuborilmaydi; kalit faqat xesh ko'rinishida saqlanadi.", "МАКЕТ: запросы не отправляются; ключ хранится только как хеш.", "MOCK: no request is sent; the key is stored only as a hash."),
    "p.check.sub": _p("Chek raqami yoki chekdagi QR havolani kiriting — chegirma haqiqiymi, ko'ring.", "Введите номер чека или QR-ссылку с чека — узнайте, настоящая ли скидка.", "Enter the receipt number or the QR link from the receipt — see if the discount is real."),
    "p.check.input": _p("Chek raqami / QR havola", "Номер чека / QR-ссылка", "Receipt number / QR link"), "p.check.go": _p("Tekshirish", "Проверить", "Check"),
    "p.check.examples": _p("Namunalar", "Примеры", "Examples"), "p.check.case": _p("Qo'mita holati", "Статус дела в Комитете", "Committee case"), "p.check.advice": _p("Nima qilish mumkin", "Что можно сделать", "What you can do"),
    "p.verdict.fake": _p("Chekda {stated}, haqiqiy chegirma: {real}%", "На чеке {stated}, реальная скидка: {real}%", "{stated} on the receipt, real discount: {real}%"),
    "p.verdict.ok": _p("Chegirma haqiqiy ko'rinadi", "Скидка выглядит настоящей", "The discount looks real"), "p.verdict.no_discount": _p("Bu chekda chegirma yo'q", "На этом чеке скидки нет", "No discount on this receipt"),
    "p.verdict.cannot_check": _p("Tekshirish uchun narxlar tarixi yetarli emas", "Недостаточно истории цен для проверки", "Not enough price history to check"),
    "p.verdict.not_found": _p("chek topilmadi", "чек не найден", "receipt not found"),
    "p.advice.fake": _p("Sotuvchidan oxirgi 30 kunlik narxlar yozuvini so'rang (187-23). \"Murojaat yuborish\" orqali Qo'mitaga xabar bering.", "Попросите у продавца запись цен за 30 дней (187-23). Сообщите в Комитет через «Подать жалобу».", "Ask the seller for the 30-day price record (187-23). Tell the Committee via \"Report a problem\"."),
    "p.advice.ok": _p("Hech narsa qilish shart emas.", "Ничего делать не нужно.", "Nothing to do."), "p.advice.no_discount": _p("Chekda eski narx ko'rsatilmagan.", "На чеке нет старой цены.", "The receipt shows no old price."),
    "p.advice.cannot_check": _p("Sotuvchidan 30 kunlik narxlar yozuvini so'rashingiz mumkin (187-23).", "Можно попросить у продавца запись цен за 30 дней (187-23).", "You can ask the seller for the 30-day price record (187-23)."),
    "p.notif.sub": _p("Ilova ichida va e-pochta/SMS (MAKET) orqali.", "В приложении и по e-mail/SMS (МАКЕТ).", "In the app and by e-mail/SMS (MOCK)."),
    "p.notif.escalated": _p("Eskalatsiya: {business}, {product} — javob muddati o'tdi", "Эскалация: {business}, {product} — срок ответа истёк", "Escalated: {business}, {product} — response deadline passed"),
    "p.notif.warning": _p("Qo'mita ogohlantirishi: {product}. Javob muddati {deadline}", "Предупреждение Комитета: {product}. Срок ответа {deadline}", "Committee warning: {product}. Answer by {deadline}"),
    "p.notif.records_request": _p("Qo'mita 30 kunlik narxlar yozuvini so'radi: {product}, muddat {deadline}", "Комитет запросил запись цен за 30 дней: {product}, срок {deadline}", "The Committee requests your 30-day price record: {product}, by {deadline}"),
    "p.notif.business_responded": _p("{business} javob berdi: {product}", "{business} ответил: {product}", "{business} responded: {product}"),
    "p.notif.corrected": _p("Tuzatish tasdiqlandi: {product}", "Исправление подтверждено: {product}", "Correction confirmed: {product}"),
    "p.notif.report_new": _p("Yangi iste'molchi murojaati: {business}", "Новая жалоба потребителя: {business}", "New consumer report: {business}"),
    "p.notif.report_approved": _p("Murojaatingiz e'lon qilindi: {business}", "Ваша жалоба опубликована: {business}", "Your report was published: {business}"),
    "p.notif.report_rejected": _p("Murojaatingiz e'lon qilinmadi: {business}", "Ваша жалоба не опубликована: {business}", "Your report was not published: {business}"),
    "p.notif.report_published": _p("Siz haqingizda iste'molchi murojaati e'lon qilindi: {product}", "Опубликована жалоба потребителя о вас: {product}", "A consumer report about you was published: {product}"),
    "perr.login_required": _p("Kirish kerak (OneID)", "Нужно войти (OneID)", "Please log in (OneID)"), "perr.forbidden": _p("Ruxsat yo'q", "Нет доступа", "Not allowed"),
    "perr.not_found": _p("Topilmadi", "Не найдено", "Not found"), "perr.bad_code": _p("Kirish kodi eskirgan", "Код входа устарел", "Login code expired"),
    "perr.unknown_action": _p("Noma'lum amal", "Неизвестное действие", "Unknown action"), "perr.bad_status": _p("Bu statusda mumkin emas", "Нельзя в этом статусе", "Not possible in this status"),
    "perr.note_required": _p("Izoh yozing", "Напишите комментарий", "Please write a note"), "perr.bad_receipt": _p("Chek raqami noto'g'ri (R-…)", "Неверный номер чека (R-…)", "Invalid receipt number (R-…)"),
    "perr.receipt_not_found": _p("Bunday chek topilmadi", "Такой чек не найден", "Receipt not found"), "perr.text_too_short": _p("Matn juda qisqa", "Слишком короткий текст", "Text too short"),
    "perr.bad_columns": _p("Faylda sana, mahsulot (yoki MXIK) va narx ustunlari bo'lishi kerak", "В файле нужны столбцы дата, товар (или МХИК) и цена", "The file needs date, product (or MXIK) and price columns"),
    "perr.bad_file": _p("Faylni o'qib bo'lmadi", "Не удалось прочитать файл", "Could not read the file"), "perr.bad_connection": _p("https:// manzil va kamida 12 belgili kalit kerak", "Нужен адрес https:// и ключ от 12 символов", "An https:// address and a key of 12+ characters are needed"),
    "perr.bad_decision": _p("Noto'g'ri qaror", "Неверное решение", "Invalid decision"),
    # design refresh (static/platform.html)
    "p.theme.to_dark": _p("Tungi rejim", "Тёмная тема", "Dark mode"), "p.theme.to_light": _p("Kunduzgi rejim", "Светлая тема", "Light mode"),
    "p.demo": _p("Demo", "Демо", "Demo"), "p.menu": _p("Menyu", "Меню", "Menu"),
    "p.fact.rise": _p("Narx oshgan", "Цена выросла", "Price rose"),
    "p.legal.basis": _p("Huquqiy asos", "Правовая основа", "Legal basis"),
    "p.legal.summary": _p("qisqacha mazmun, rasmiy matn emas", "краткое изложение, не официальный текст", "summary, not the official text"),
    "p.ai_notice": _p("AI faqat tavsiya beradi; ogohlantirish faqat inspektor tasdiqlagandan keyin yuboriladi (O'RQ-1115, 7-1-modda).",
                      "ИИ только рекомендует; предупреждение отправляется только после одобрения инспектора (ЗРУ-1115, ст. 7-1).",
                      "AI only recommends; a warning is sent only after inspector approval (ZRU-1115, Art. 7-1)."),
    "p.shap.up": _p("xavfni oshiradi", "повышает риск", "raises risk"), "p.shap.down": _p("xavfni kamaytiradi", "снижает риск", "lowers risk"),
    "p.unit.mln": _p("mln", "млн", "mln"), "p.unit.k": _p("ming", "тыс.", "k"),
}
_FEATS = {"old_vs_min30": ("eski narx / 30 kunlik minimum", "старая цена / минимум 30 дней", "old price / 30-day lowest"),
          "sale_vs_min30": ("aksiya narxi / 30 kunlik minimum", "цена акции / минимум 30 дней", "sale price / 30-day lowest"),
          "coverage_days": ("30 kunda chekli kunlar", "дни с чеками за 30 дней", "days with receipts in 30 days"), "days": ("aksiya davomiyligi", "длительность акции", "promotion length"),
          "real_pct_vs_old": ("eski narxga nisbatan chegirma", "скидка к старой цене", "discount vs old price"), "label_gap": ("e'lon va haqiqiy % farqi", "разница заявленного и реального %", "stated vs real %"),
          "old_charged_share90": ("90 kunda eski narxdagi kunlar ulushi", "доля дней по старой цене за 90 дн.", "share of 90 days at the old price"),
          "old_margin_ratio": ("eski narx ustamasi / odatiy", "наценка старой цены / обычная", "old-price margin / normal"), "sale_margin_ratio": ("aksiya ustamasi / odatiy", "наценка акции / обычная", "sale margin / normal"),
          "old_vs_market": ("eski narx / boshqa do'konlar", "старая цена / другие магазины", "old price / other shops"), "pump_ratio": ("aksiyadan oldin narx oshishi", "рост цены перед акцией", "price rise before the promotion"),
          "pump_excess": ("xarajat bilan izohlanmagan oshish", "рост, не объяснённый затратами", "rise not explained by cost"), "market_raise": ("bozor narxi o'zgarishi", "изменение рыночной цены", "market price change"),
          "cost_raise": ("xarid narxi o'zgarishi", "изменение закупочной цены", "purchase cost change"), "is_agri": ("qishloq xo'jaligi mahsuloti", "сельхозпродукция", "agricultural product"),
          "old_charged_days90": ("eski narxda sotilgan kunlar (90)", "дни продаж по старой цене (90)", "days sold at the old price (90)"),
          "old_units90": ("eski narxda sotilgan dona (90)", "продано по старой цене, шт. (90)", "units sold at the old price (90)"),
          "old_vs_max90": ("eski narx / 90 kunlik maksimum", "старая цена / максимум 90 дней", "old price / 90-day highest"),
          "old_vs_base150": ("eski narx / 61–150 kun oldingi narx", "старая цена / цена 61–150 дн. назад", "old price / price 61–150 days before"),
          "sale_vs_base150": ("aksiya narxi / 61–150 kun oldingi narx", "цена акции / цена 61–150 дн. назад", "sale price / price 61–150 days before"),
          "cost_ratio150": ("xarid narxi / 61–150 kun oldin", "закупка / 61–150 дн. назад", "purchase cost / 61–150 days before"),
          "base_excess150": ("narx oshishi xarajat oshishidan ortiq", "рост цены сверх роста затрат", "price rise above cost rise"),
          "rise_31_60": ("31–60 kun oldin narx oshishi", "рост цены за 31–60 дней до акции", "price rise 31–60 days before"),
          "margin_jump": ("aksiyadan oldin ustama sakrashi", "скачок наценки перед акцией", "margin jump before the promotion"),
          "sale_vs_market": ("aksiya narxi / boshqa do'konlar", "цена акции / другие магазины", "sale price / other shops"),
          "history_days150": ("150 kunda chekli kunlar", "дни с чеками за 150 дней", "days with receipts (150 d)"),
          "promos_per_year_shop": ("do'konning yillik aksiyalari", "акций магазина в год", "shop's promotions per year"),
          "promos_pair": ("shu mahsulotdagi aksiyalar", "акций по этому товару", "promotions on this product"),
          "days_since_prev_promo_pair": ("oldingi aksiyadan beri kun", "дней с прошлой акции", "days since previous promotion")}
PLATFORM_TEXTS.update({f"p.feat.{k}": _p(*v) for k, v in _FEATS.items()})
PLATFORM_TEXTS["p.biz.sent"] = _p("Javobingiz yuborildi, inspektor xabardor qilindi", "Ответ отправлен, инспектор уведомлён",
                                  "Your answer was sent; the inspector has been notified")
TEXTS.update(PLATFORM_TEXTS)
