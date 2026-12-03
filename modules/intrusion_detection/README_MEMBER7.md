# Member 7 — AI Guard & IDS  (`modules/intrusion_detection/`)

الدرع الدفاعي للمشروع: بيسجّل كل طلب في SQLite، بيمنع Brute-Force بـ Rate Limiting وحظر مؤقت، وعليه طبقة AI (Isolation Forest) للسلوك الغريب.

## الملفات
| الملف | الوظيفة |
|---|---|
| `ai_guard.py` | الموديول الأساسي + العقد المتفق عليه مع Member 8 |
| `train_model.py` | يولّد بيانات محاكاة، يدرّب Isolation Forest، ويقيس الأداء |
| `attack_simulator.py` | محاكاة هجوم Brute-Force للعرض الحي (CLI + دالة للـ API) |
| `models/isolation_forest.joblib` | الموديل المدرّب |
| `../../tests/test_ai_guard.py` | 23 اختبار |
| `../../dataset/ids_*.csv` | بيانات التدريب والاختبار |
| `../../docs/ids_metrics.json` | نتائج القياس |

## القواعد (قابلة للتعديل من أول `ai_guard.py`)
| الحالة | الشرط (آخر 60 ثانية) | النتيجة |
|---|---|---|
| WARNING | ≥ 3 محاولات فاشلة، أو ≥ 15 طلب | `allowed=True`, Medium |
| BLOCKED | ≥ 5 محاولات فاشلة، أو > 20 طلب | `allowed=False`, Critical, حظر دقيقتين |
| WARNING (AI) | الموديل شاف الجلسة شاذة (بعد 3 أحداث على الأقل) | `allowed=True`, Medium |

* محاولات الفشل = `success=False` أو `event_type="TAMPER"` (GCM InvalidTag / AAD).
* **الحظر قراره حتمي بالقواعد فقط**؛ الـ AI بيرفع WARNING بس عشان ما يعملش حظر غلط.
* لو ملف الموديل مش موجود أو scikit-learn مختلف الإصدار → الموديول يكمّل بالقواعد بدون ما يقع.

## الدمج في المشروع (`server.py`)
* `server.py` فيه نفس أسماء الدوال القديمة (`log_security_event` و`is_ip_blocked`) لكنها دلوقتي بتنادي `ai_guard`، فمفيش تعديل في مسارات `/api/encrypt` و`/api/decrypt`.
* نفس `neurocrypt.db` ونفس جدولي `security_events` و`blocked_clients` (عمود `client_ip`). الموديول بيضيف تلقائياً أعمدة `endpoint` و`message` و`reason` لو مش موجودة، ومبيمسحش بيانات قديمة.
* `GET /api/security/events` بيرجّع كمان `message`، وفيه route جديد `GET /api/security/blocked`.
* `POST /api/security/simulate-attack` بيهاجم IP الجهاز نفسه (زي الأول): الحظر عند المحاولة 5، وبعدها `/api/decrypt` يرجّع HTTP 429 لمدة دقيقتين.
* بيطبع عند التشغيل: `AI Guard: Isolation Forest + rules` أو `rules only`.
* لو ملف الموديل مش بيتقري (إصدار numpy/scikit-learn مختلف) الموديول بيعيد تدريبه تلقائياً في أقل من ثانية.
* الأوقات في الجداول **UTC**.

## التشغيل (Windows / PowerShell من مجلد المشروع)
```powershell
pip install scikit-learn joblib numpy pytest
python -m modules.intrusion_detection.train_model          # (اختياري) إعادة التدريب + القياس
pytest tests/test_ai_guard.py -v                           # الاختبارات
python -m modules.intrusion_detection.attack_simulator     # عرض الهجوم
```

## نتائج القياس (بيانات محاكاة)
| المقياس | القيمة |
|---|---|
| Detection Rate — الموديل لوحده | 61.5% (Brute-Force 98% · Slow-Tampering 86.8% · Flooding 0%) |
| Detection Rate — قواعد + موديل | **100%** (Flooding بيتغطّى بالـ Rate Limit) |
| False Positive — الموديل لوحده | 1.3% |
| False Positive — قواعد + موديل | 4% (كلها WARNING مش حظر) |
| زمن الاستجابة للدالة كلها | ~6.5 ms متوسط، ~12.6 ms (p95) |

> ⚠️ الأرقام دي على بيانات **محاكاة** من توليدنا، مش traffic حقيقي — اذكروا ده بصراحة في المناقشة.
> Isolation Forest ضعيف مع القيم الأعلى بكتير من نطاق التدريب (Flooding)، ولهذا الطبقتين مع بعض.

## حدود معروفة (جاهز للأسئلة)
* الحظر بالـ `client_id` (IP أو Session)؛ مهاجم يغيّر الـ IP يتخطاه — ده Proof of Concept تعليمي.
* لو شغّلتوا أكتر من عملية Uvicorn (workers) كل واحدة بتستخدم SQLite نفسه بأمان، لكن الـ lock داخل العملية فقط.
