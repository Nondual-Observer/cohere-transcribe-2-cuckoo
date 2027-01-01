> **Единый движок:** **[Cuckoo Engine v3.0.0 (libsph)](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0)** запускает все ранее выпущенные контейнеры `.sph` (LLM и ASR поколений v1/v2/v3/v4) без переконвертации на Linux CUDA 12.4, macOS Apple Metal, Linux CPU и Windows x64. Подробнее в [инструкции по переходу](https://github.com/Nondual-Observer/cuckoo-runtime/blob/main/docs/MIGRATION_V1_V2_TO_V3.md).

# Cohere Transcribe 2.0 Cuckoo (4-8s-4 4.6 bpw · 1,15 ГБ и Nano 4-8-8 5.1 bpw · 288 МБ)

[![Cuckoo Runtime](https://img.shields.io/badge/Runtime-v3.0.0-blue.svg)](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[English README](README.md)** · **[Статья (RU)](article/ARTICLE_RU.md)** · **[Article (EN)](article/ARTICLE_EN.md)** · **[Cuckoo Engine v3.0.0](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0)** · **[Веса 2.15B (HF)](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo)** · **[Веса Nano (HF)](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-Nano-DOT-Cuckoo)** · **[Коллекция Cuckoo](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)** · **[Спецификация .sph](docs/SPH_V30_COHERE_SPEC.md)** · **[Датасеты и лицензии](DATASETS_AND_LICENSES.md)**

> **Автор:** И. М. Жук ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Базовые модели:** [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2,15 млрд, Apache-2.0) и [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (456 млн, Apache-2.0)  
> **Веса:** [репозиторий 2.15B](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo) (`cohere_transcribe_2_cuckoo.sph`) и [репозиторий Nano](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-Nano-DOT-Cuckoo) (`cohere_transcribe_2_nano_cuckoo.sph`)  
> **Теория (ТНР):** [Том I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Том II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **Лицензия:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)). **No patent license is granted for commercial use.**  
> **Патентные заявки РФ (ФИПС):** № 2026137954, № 2026137952, № 2026138012, № 2026138010, № 2026138007, № 2026138397, № 2026138399.

Cohere Transcribe 2.0 Cuckoo переводит Cohere Transcribe 2.0 (2,15 млрд, схема Cuckoo 4-8s-4 с честной битностью 4,59 bpw) и Cohere Transcribe 2.0 Nano (456 млн, схема Cuckoo 4-8-8 с честной битностью 5,06 bpw, 14 языков) в автономные data-free контейнеры `.sph` без дообучения и калибровочного аудио. Внутри единого файла хранятся веса, свёрнутые в FP64 нормы BatchNorm, точные FP32 мел-фильтры и полный словарь на 16 384 токена, а исполнение идёт через [Cuckoo Engine v3.0.0](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0) (срез 6ccfdc6) с интерфейсом C11 ABI v1.7 на 213 символов, пакетным мультиклиповым батчингом GPU, выравниванием слов 10 мс ABI v16 и исправлением SentencePiece byte-fallback через `include/sph/*.h`, `cuckoo_asr` и `python/cuckoo_engine.py`. Подробный разбор приведён в [статье релиза](article/ARTICLE_RU.md).

![Спецификации модели: Cohere Transcribe 2.0 (2.15B)](cards/card_cohere_cuckoo_01_specs_ru.png)

Старшая модель Cohere Transcribe 2.0 (2.15B) сжимается с 4,30 ГБ в 16-bit BF16 до единого файла 1,15 ГБ (в 3,74 раза компактнее) при защите лишь трёх структурных якорей и без калибровочных данных, а младшая версия Nano 456M уменьшается с 0,91 ГБ до 288 МБ (в 3,16 раза).

![Спецификации модели: Cohere Transcribe 2.0 Nano (456M)](cards/card_cohere_cuckoo_01b_specs_nano_ru.png)

*Компактная Cohere Transcribe 2.0 Nano (456M) уменьшается с 0,91 ГБ до 288 МБ (в 3,16 раза) за счёт data-free подгонки масштаба ALS-5 и 8-битной защиты точечной свёртки Conv2 и 4-слойного декодера.*

- **Рабочая память (2.15B и Nano на CPU, Apple GPU и NVIDIA GPU):** на Intel Xeon AVX2 без видеокарты автономный C++17 снижает пиковое ОЗУ в 3,96 раза для 2.15B (1,35 против 5,36 ГБ) и в 4,25 раза для Nano (0,46 против 1,97 ГБ). На Apple M1 Max GPU активная память падает в 3,33 и 3,24 раза, а на Tesla T4 пиковая видеопамять сокращается в 3,48 и 2,42 раза.

![Рабочая память: Cohere Transcribe 2.0 и Nano (RU)](cards/card_cohere_cuckoo_02_memory_ru.png)

- **Скорость на GPU (Apple M1 Max и NVIDIA Tesla T4, Cuckoo Runtime v0.2.3):** на NVIDIA Tesla T4 плотный мультиклиповый батчинг GPU в Cuckoo Runtime v0.2.3 достигает **95,0x реального времени** на 2.15B (4,40% макро-WER на 5 полных сплитах Open ASR объёмом 17,0 ч; в 1,91 раза быстрее отдельного CUDA-движка 49,7x) и **177,6x реального времени** на Nano (5,14% макро-WER; в 2,18 раза быстрее отдельного CUDA 81,4x; `benchmarks/cohere_open_asr_t4_batched.json`) при паритете 28/28 между пакетным и одиночным режимом, выравнивании слов 10 мс и исправлении SentencePiece byte-fallback. На Apple M1 Max GPU движок достигает 42,7x на 2.15B (в 2,05 раза быстрее 16-bit FP16) и 108,6x на Nano (в 2,81 раза быстрее FP16).

![Скорость GPU: Cohere Transcribe 2.0 и Nano (RU)](cards/card_cohere_cuckoo_03_speed_gpu_ru.png)

- **Скорость чистого CPU на x86_64 AVX2 (1 физ. ядро Intel Xeon, 2 потока):** без GPU и без Python автономный C++17 AVX2 ускоряет 2.15B в 2,33 раза до реального времени (1,00x против 0,43x) и удваивает скорость Nano в 2,00 раза (3,80x против 1,90x; 3,59x на 1 потоке).

![Скорость чистого CPU на x86_64 AVX2 (RU)](cards/card_cohere_cuckoo_03b_speed_cpu_x86_ru.png)

- **Скорость чистого CPU на ARM64 NEON с SDOT (8 ядер, без GPU):** движок C++17 ARM64 достигает 15,7x реального времени на 2.15B (**в 5,26 раза быстрее PyTorch FP32 BLAS**, или в 23,8 раза быстрее программной эмуляции PyTorch BF16) и 33,1x на Nano (**в 3,77 раза быстрее PyTorch FP32 BLAS**, или в 10,9 раза против программного BF16; 12,4x на 1 ядре).

![Скорость чистого CPU на ARM64 NEON (RU)](cards/card_cohere_cuckoo_03c_speed_cpu_arm_ru.png)

*Зачем нужен этот замер и почему на ARM64 такой большой отрыв: сборка C++17 ARM64 предназначена для ARM-машин без видеокарты (облачные серверы AWS Graviton и Ampere, Raspberry Pi 5, смартфоны, ноутбуки на Windows ARM), а процессор Apple M1 Max выступает здесь эталонным 8-ядерным ARM64-стендом (на самом Mac используют GPU-движок MLX Metal). У архитектуры ARM64 вдвое больше векторных регистров (32 против 16 у x86 AVX2) и есть родная инструкция SDOT для умножения 8-битных чисел за один шаг, тогда как PyTorch на CPU без аппаратного BF16-ускорения конвертирует веса программно; даже принудительный FP32 BLAS остаётся в 3,77 – 5,26 раза медленнее при расходе ОЗУ в 6 – 9 раз больше.*

- **Open ASR Leaderboard v1.18.2 (69 884 записи, 154,6 ч, 0% обрывов):** по всем 7 полным открытым сплитам data-free Cuckoo 2.15B (1,15 ГБ) держит паритет с 16-bit на уровне 4,40% против 4,39% (+0,01 п.п.), а 288 МБ Cuckoo Nano снижает ошибку на 0,15 п.п. ниже опубликованного 16-bit Nano (5,07% против 5,22%) и выигрывает контрольный прогон 16-bit Nano с `language=en` на URGENT 2024 (8,70% против 8,94%).

![Бенчмарки Open ASR Leaderboard v1.18.2: 2.15B и Nano (RU)](cards/card_cohere_cuckoo_04_open_asr_ru.png)

- **Живая речь и акценты (425 записей, 15 367 слов):** на Monsoon-US, LIVA Accented и 41-минутных интервью CORAAL на Apple M1 Max версия Cuckoo 2.15B снижает среднюю ошибку на 0,17 п.п. ниже 16-bit (6,67% против 6,84%, ноль петель на этих 425 записях), а Cuckoo Nano удерживает 7,77% против 7,66% и обходит 16-bit Nano на CORAAL (8,45% против 8,50%). На 50 клипах тишины и шума без внешнего VAD сборка 2.15B остаётся чистой в 48 из 50 случаев (96%).

![Живая речь и акценты: 2.15B и Nano (RU)](cards/card_cohere_cuckoo_05_conversational_ru.png)

## Сводка Open ASR Leaderboard v1.18.2 (100% сплиты, beam = 1)

| Сплит Open ASR (100%) | 16-bit 2.15B ↓ | **Cuckoo 4-8s-4 2.15B ↓** | 16-bit Nano ↓ | **Cuckoo 4-8-8 Nano ↓** |
| :--- | :---: | :---: | :---: | :---: |
| AMI-Cleaned (7 715) | **6,52%** | 6,54% | **7,70%** | 7,73% |
| Earnings-22-Cleaned-AA (341) | 4,27% | **4,17%** | **5,05%** | 5,07% |
| GigaSpeech-Cleaned (18 757) | **7,11%** | 7,15% | 7,33% | **7,32%** |
| SPGISpeech clean (39 341) | **1,98%** | **1,98%** | **2,18%** | **2,18%** |
| URGENT 2024 шум (1 000) | **6,77%** | 6,91% | 9,82% (8,94%*) | **8,70%** |
| Monsoon Indian EN (2 102) | 2,75% | **2,73%** | **2,85%** | 2,89% |
| VoxPopuli-Cleaned-AA (628) | 1,34% | **1,31%** | **1,60%** | **1,60%** |
| **Среднее по 7 открытым (69 884)** | **4,39%** | **4,40%** | **5,22% (5,09%*)** | **5,07%** |
| URGENT 2024 Clean (1 000) | н/д | **3,86%** | н/д | 4,21% |
| VoiceCodeBench (300) | н/д | **6,91%** | н/д | 7,49% |

*Официальный подсчёт Hugging Face Open ASR Leaderboard v1.18.2 (`kaldialign` со склейкой составных слов, штатный английский нормализатор, режим clean на SPGISpeech и verbatim на остальных сплитах по протоколу Cohere PR #325), жадный режим (beam = 1), 0% здоровых обрывов на всех 142 368 прогонах. Колонки 16-bit 2.15B и 16-bit Nano приведены по опубликованным таблицам Open ASR v1.18 от Cohere; знаком `*` отмечен наш контрольный прогон 16-bit Nano на Tesla T4 с явным `language=en` на URGENT 2024 (8,94% WER, среднее по 7 сплитам 5,09% против 5,07% у Cuckoo Nano). Полный протокол в [`benchmarks/self_reported_metrics.json`](verification/self_reported_metrics.json).*

## Диалоговые корпуса и проверка на 14 языках

| Набор (100% сплит) | 16-bit 2.15B ↓ | **Cuckoo 4-8s-4 2.15B ↓** | 16-bit Nano ↓ | **Cuckoo 4-8-8 Nano ↓** |
| :--- | :---: | :---: | :---: | :---: |
| Monsoon-US (382 клипа, WER) | 2,96% | **2,90%** | 3,17% | 3,31% |
| LIVA Accented (39 реплик, WER) | 9,86% | **9,38%** | 11,30% | 11,54% |
| CORAAL DCB/VLD (41 мин, WER) | 7,69% | 7,73% | 8,50% | **8,45%** |
| **Среднее по 3 наборам** | **6,84%** | **6,67%** | **7,66%** | **7,77%** |
| Эталон 28 клипов (14 языков, CER) | 0,000% (28/28) | 0,610% (21/28) | 0,000% (28/28) | 0,451% (19/28) |

*Все 4 модели замерены в одинаковых условиях на Apple M1 Max в режиме verbatim с пунктуацией; CER на 28 эталонных клипах 14 языков посчитан к собственному эталону NeMo каждой базовой модели (`tests/samples.json`). Опциональный режим конвертера (`--h64-gptq`, 116 непересекающихся валидационных клипов) поднимает совпадение 2.15B до 25/28 (0,098% CER) и снижает диалоговый WER до 6,61%, но ухудшает деловые звонки Earnings-22 на +0,20 п.п.; поэтому в релиз выпущены полностью data-free контейнеры.*

## Контейнеры весов и готовый бинарный SDK (Cuckoo Engine v3.0.0)

| Файл | Базовая модель / назначение | Точный размер | Сжатие | SHA-256 |
| :--- | :--- | ---: | :---: | :--- |
| `cohere_transcribe_2_cuckoo.sph` | Cohere Transcribe 2.0 (2.15B, Cuckoo 4-8s-4, 4,59 bpw) | 1,15 ГБ (1 147 592 951 байт) | 3,74x | `3f7dd210c76ac28e52a19c15dc8001c10671b35c5a1748dcc780ca83e5d24dc1` |
| `cohere_transcribe_2_nano_cuckoo.sph` | Cohere Transcribe 2.0 Nano (456M, Cuckoo 4-8-8, 5,06 bpw) | 288 МБ (288 445 175 байт) | 3,16x | `55d087b38e4f26601f7ffc52c3a16f3262a93f63a9e5efbc9025b25247e66818` |
| `config.json` | Метаданные Hugging Face и `quantization_passport` | 1,5 КБ | н/д | см. `SHA256SUMS.txt` |
| [cuckoo-engine-bin-linux-x86_64-cuda.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cuda.tar.gz) | Cuckoo Engine v3.0.0 Linux x86-64 CUDA 12.4 static (sm_75 – sm_90, glibc 2.35) | 35,74 МБ (35 743 054 Б) | н/д | `42d12995ab98c6ebf3b78e02f247dda2386c6881ca440717ee227ea8eb740c47` |
| [cuckoo-engine-bin-macos-arm64-metal.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-macos-arm64-metal.tar.gz) | Cuckoo Engine v3.0.0 macOS arm64 Apple Metal (M1 – M4) + NEON CPU | 2,02 МБ (2 024 167 Б) | н/д | `ecfb2774e95eaca3aab43766aff48bb1925e96308e28fee505344bae8c9cefeb` |
| [cuckoo-engine-bin-linux-x86_64-cpu.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cpu.tar.gz) | Cuckoo Engine v3.0.0 Linux x86-64 CPU (glibc 2.35, AVX-512 / AVX2 / scalar) | 1,84 МБ (1 838 786 Б) | н/д | `7480b5479ee7aa64618ec50bc67885cad35d9745a4064e638d5003dc6c4830ec` |
| [cuckoo-engine-bin-windows-x86_64.zip](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-windows-x86_64.zip) | Cuckoo Engine v3.0.0 Windows x64 MSVC 2022 CPU (AVX-512 / AVX2 / scalar) | 2,75 МБ (2 745 953 Б) | н/д | `239cc886d2ca1c31e8c40a4ab68e831ecfa5192d7b8fb2cdf597d470533828c9` |
## Готовый бинарный SDK и быстрый старт

- **Apple Silicon (Metal + NEON):** macOS с 8 – 16 ГБ ОЗУ, распакуйте архив cuckoo-engine-bin-macos-arm64-metal.tar.gz в папку репозитория либо укажите путь в переменной `CUCKOO_ENGINE_DIR`.
- **NVIDIA GPU (CUDA + AVX2):** Linux x86_64 от 1 ГБ VRAM (Nano) или от 2 ГБ VRAM (2.15B), распакуйте архив cuckoo-engine-bin-linux-x86_64-cuda.tar.gz.
- **Чистый CPU (AVX2 / NEON, без GPU):** сборка и компилятор не нужны, распакуйте cuckoo-engine-bin-linux-x86_64-cpu.tar.gz (либо передайте `--backend cpu` на macOS ARM64), число потоков задаётся ключом `--threads`.

```bash
# 1. Скачать контейнеры весов и конфиг с Hugging Face (2.15B и/или Nano 456M), распаковать бинарный SDK под платформу
huggingface-cli download Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo \
  cohere_transcribe_2_cuckoo.sph cohere_transcribe_2_nano_cuckoo.sph config.json --local-dir .
# (Отдельная карточка Nano: huggingface-cli download Nondual-Observer/Cohere-Transcribe-2.0-Nano-DOT-Cuckoo cohere_transcribe_2_nano_cuckoo.sph config.json --local-dir .)
tar -xzf cuckoo-engine-bin-macos-arm64-metal.tar.gz
export CUCKOO_ENGINE_DIR="$PWD/cuckoo-engine-bin-macos-arm64-metal"

# 2. Автономная проверка целостности, ABI-самотест и модульные тесты (0 GPU, без внешних пакетов)
python3 verification/verify_repo_integrity.py
python3 run_cohere.py --self-test
python3 -O -m unittest discover -s tests -v

# 3. Прямой запуск C++17 CLI без Python (16 кГц моно WAV; скоростной режим turbo включён по умолчанию)
"$CUCKOO_ENGINE_DIR/bin/cuckoo_asr" --model cohere_transcribe_2_nano_cuckoo.sph \
  --audio sample.wav --json

# 4. Python ctypes SDK без внешних зависимостей (python/cuckoo_engine.py)
python3 -c '
import sys; sys.path.insert(0, "python")
from cuckoo_engine import CuckooModel
with CuckooModel("cohere_transcribe_2_nano_cuckoo.sph") as m, m.create_session(backend="auto") as s:
    r = s.transcribe_wav("sample.wav", language="en")
    print(r.backend_name, f"{r.rtfx:.1f}x RT:", r.text)
'

# 5. Полный CLI репозитория (MP3/M4A/WAV, 14 языков, режимы clean/verbatim, субтитры SRT/VTT)
pip install -r requirements.txt
python3 run_cohere.py --sph cohere_transcribe_2_cuckoo.sph --audio sample.mp3 --backend auto --lang auto --srt sample.srt
python3 run_cohere.py --sph cohere_transcribe_2_nano_cuckoo.sph --audio sample.wav --backend auto --lang en

# 6. Локальный OpenAI-совместимый HTTP-сервер (/v1/audio/transcriptions, /v1/models, /health)
python3 server_cohere.py --sph cohere_transcribe_2_cuckoo.sph --backend auto --port 8000
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@sample.mp3 -F model=cohere-transcribe-2-cuckoo -F response_format=verbose_json

# 7. Воспроизведение сплитов Open ASR Leaderboard v1.18.2 (--streaming без записи кэша на диск)
python3 eval.py --sph cohere_transcribe_2_cuckoo.sph --splits voxpopuli_aa,earnings22_aa_chunked
```

Поддерживаемые 14 языков: английский (en), арабский (ar), вьетнамский (vi), греческий (el), испанский (es), итальянский (it), китайский (zh), корейский (ko), немецкий (de), нидерландский (nl), польский (pl), португальский (pt), французский (fr) и японский (ja), плюс автоопределение языка (auto). Русский язык в базовой модели Cohere отсутствует. Флаг `--mode clean` убирает слова-паразиты, `--mode verbatim` (по умолчанию) сохраняет дословную расшифровку.

- `--turbo` (`compute="turbo"`, **включён по умолчанию**): активирует 5-слойный Conv2d-препроцессор на GPU, матричные блоки половинной точности с накоплением в FP32, переупаковку весов и быстрые целочисленные ядра CPU сразу из коробки.
- `--strict-fp32` (`compute="strict_fp32"`): эталонный побитовый режим полной точности FP32.
- `--unload-encoder` и `--print-effective-config` (`s.effective_config()`): выгрузка кодировщика после аудиопрохода или вывод активных флагов в JSON.

## Содержимое репозитория

- `article/`: основная статья релиза ([RU](article/ARTICLE_RU.md), [EN](article/ARTICLE_EN.md)).
- `include/sph/` и `python/cuckoo_engine.py`: замороженные C11-заголовки ABI и Python ctypes SDK без зависимостей для бинарного рантайма `libsph_shared`.
- `run_cohere.py`, `server_cohere.py`, `eval.py` и `requirements.txt`: единый CLI, Python API, OpenAI-совместимый HTTP-сервер и скрипт оценки Open ASR v1.18.2.
- `engine/vad.py`: встроенный спектральный детектор голосовой активности с опциональной поддержкой Silero VAD.
- `converter/`: сборщик контейнера ([`convert_cohere_transcribe_2_to_sph.py`](converter/convert_cohere_transcribe_2_to_sph.py)) с пресетами `--preset 2b`, `--preset nano` и опциональным режимом `--h64-gptq`.
- `tests/`: автономные модульные, ABI и интеграционные тесты (`python3 -O -m unittest discover -s tests -v`).
- `cards/`, `docs/`, `verification/`: карточки RU/EN, [спецификация формата](docs/SPH_V30_COHERE_SPEC.md), воспроизводимые логи бенчмарков автора и верификатор.

## Цитирование

```bibtex
@misc{zhuk2026coherecuckoo,
  author       = {Zhuk, Igor M.},
  title        = {Cohere Transcribe 2.0 Cuckoo: Data-Free 4-Bit Standalone Builds (2.15B and Nano 456M) for GPU and Pure CPU},
  year         = {2026},
  url          = {https://github.com/Nondual-Observer/cohere-transcribe-2-cuckoo}
}
```

## Поддержка исследования

Проект развивается как независимое открытое исследование. Поддержка идёт на вычислительные ресурсы и открытые проверки.

| Валюта | Сеть | Адрес |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## Лицензия и патентное уведомление

Обёртки SDK, CLI-утилиты, формат контейнера `.sph`, конвертер и сжатые веса распространяются по лицензии **Cuckoo Non-Commercial Research License v1.0** ([LICENSE](LICENSE)) строго для некоммерческих исследований и личной оценки. **No patent license is granted for commercial use.** Приоритет защищён патентными заявками РФ (ФИПС) № 2026137954, № 2026137952, № 2026138012, № 2026138010, № 2026138007, № 2026138397 и № 2026138399. Атрибуция базовых моделей CohereLabs/cohere-transcribe-2.0 и CohereLabs/cohere-transcribe-2.0-nano (Apache-2.0) сохранена в [DATASETS_AND_LICENSES.md](DATASETS_AND_LICENSES.md).
