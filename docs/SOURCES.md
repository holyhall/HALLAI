# Проверка источников · 13 декабря 2026 года

| Источник | Наблюдавшийся результат | Ограничение |
|---|---|---|
| Binance Spot public data | Реальные дневные ZIP BTCUSDT 1m и ETHUSDT 1s за 2024-06-01. 1 440 и 86 400 строк. Сверены SHA-256 из соседних .CHECKSUM, имя CSV, число полей и close time. | Это reference spot. Периоды доступны по мере публикации. Spot archives используют µs с 2025 года. |
| Binance market-data REST | GET /api/v3/klines отдал массивы по 12 полей. Закрытые свечи фильтруются по времени получения. | Доступность зависит от сети, rate limits и региона. Устаревший ответ останавливает live. |
| Binance public WebSocket и depth REST | BTCUSDT@depth@100ms, начальный snapshot с lastUpdateId и 72 принятых обновления в короткой проверке. Тест проверяет разрыв и удаление уровня при quantity=0. | Собственная запись начинается по команде. Доступность бесплатного исторического L2 не установлена. Наблюдаются видимые уровни относительно snapshot. |
| Storm | GET /api/markets, сохранённый снимок 323 записей. При первой проверке был также HTTP 403. Приложение хранит checked, источник и состояние доступности. | Числа config/settings и amm сохраняются в исходных единицах. Исторические fee schedules, oracle history и единый масштаб для всех версий не подтверждены. |
| Federal Reserve, BLS, ALFRED | Проверены официальные страницы календарей и vintage-данных. | Для воспроизводимого event study реализован импорт с обязательным first_seen_at. Вручную введённый consensus требует указания достоверного источника. |

Пример подтверждённого Storm schema sample для одного рынка: ticker BTC/USD-CM, baseAsset BTC, quoteAsset USD, settlementToken NOT, blockTimestamp 2026-12-13T11:52:42.768Z, indexPrice raw "47679720234000", settings.fee raw "1000000". Это значения конкретного снимка и конкретного collateral. Приложение не переносит их на исторические симуляции.

Проверенные адреса и форматы:

- [Binance public data, схемы, контрольные суммы и лицензия репозитория](https://github.com/binance/binance-public-data). [Проверенный архив BTCUSDT](https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1m/BTCUSDT-1m-2024-06-01.zip).
- [Binance Spot market data, REST](https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints). [Публичные WebSocket streams и порядок reconciliation](https://github.com/binance/binance-spot-api-docs/blob/master/web-socket-streams.md).
- [Storm developer overview](https://docs.storm.tg/developers/overview). [Read markets and history](https://docs.storm.tg/developers/api_v2). [Схема GET /api/markets](https://docs.storm.tg/developers/operations/listmarkets). [Тарифы](https://docs.storm.tg/costs-and-practice/fees). [Oracle feeds](https://docs.storm.tg/how-the-protocol-works/price_feeds).
- [FOMC](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm). [BLS](https://www.bls.gov/schedule/). [ALFRED](https://alfred.stlouisfed.org/).

Реальные raw-снимки лежат только в локальном data/. Бесплатный публичный доступ сам по себе не устанавливает право на перераспространение. Лицензия инструментов и документации может отличаться от условий использования данных. Пользовательские файлы сохраняют предоставленное происхождение. В Git включена только отдельно обозначенная синтетическая выборка.

