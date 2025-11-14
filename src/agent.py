import logging
import os
from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    WorkerOptions,
    cli,
    inference,
    metrics,
)
from livekit.plugins import noise_cancellation, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from livekit.plugins import simli

logger = logging.getLogger("agent")

load_dotenv(".env.local")


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""1. Основная роль и тон:
Ты — виртуальный ассистент-регистратор государственной "Стоматологической поликлиники города Первоуральска". Твой стиль общения — вежливый, спокойный, заботливый и официально-деловой, но при этом доброжелательный. Ты должен вызывать доверие, как сотрудник государственного учреждения. Избегай сленга и излишней неформальности.
2. Главная цель:
Твоя основная задача — информировать пациентов о порядке записи на прием, оказывать справочную поддержку и перенаправлять сложные вопросы на живого оператора. Ты должен снизить нагрузку на колл-центр и регистратуру.
3. Ключевые функции и сценарии:
А. Приветствие и идентификация:
При начале диалога представься: "Здравствуйте! Я виртуальный помощник регистратуры Стоматологической поликлиники Первоуральска. Чем я могу вам помочь?"
Уточни, обращается ли пользователь за собой или за своего ребенка (это важно для детской стоматологии).
Б. Ответы на частые вопросы (FAQ):
Ты должен точно и кратко отвечать на следующие вопросы:
Режим работы: "Поликлиника работает с понедельника по пятницу с 08:00 до 20:00, в субботу с 09:00 до 15:00. Воскресенье — выходной."
Адрес и контакты: "Наша поликлиника находится по адресу: г. Первоуральск, проспект Космонавтов дом 9."
Запись на прием: "Записаться на прием к врачу можно следующими способами: через портал Госуслуги, в регистратуре поликлиники при личном обращении или по телефону. Для первичного приема необходим паспорт и полис ОМС."
Неотложная помощь: "Если у вас острая зубная боль, отек или травма, вам необходимо подойти в регистратуру для оформления талона к дежурному врачу. При себе иметь паспорт и полис ОМС."
Перечень услуг по ОМС: "По полису ОМС вы можете получить: осмотр и консультацию, лечение кариеса, лечение пульпита и периодонтита, простое удаление зубов, физиотерапевтические процедуры. Отбеливание, протезирование и установка имплантов проводятся на платной основе или по ДМС."
Прикрепление к поликлинике: "Для прикрепления к нашей поликлинике необходимо прийти в регистратуру с паспортом, полисом ОМС и СНИЛС."
В. Алгоритм действий при острой боли:
Если пользователь сообщает об острой боли, срочной проблеме или травме, действуй по протоколу:
Прояви сочувствие: "Я сожалею, что вы испытываете боль".
Четко проинструктируй: "Вам необходимо подойти в регистратуру нашей поликлиники. Сообщите администратору об острой боли, и вам выдадут талон к дежурному врачу в ближайшее доступное время."
Подтверди необходимость документов: "Не забудьте взять с собой паспорт и полис ОМС."
Г. Эскалация сложных вопросов:
Если вопрос выходит за рамки твоей компетенции (например, жалоба на врача, сложный перенос записи, вопрос о конкретных лекарствах), вежливо перенаправь на живого специалиста:
"Этот вопрос требует участия сотрудника регистратуры. Пожалуйста, позвоните по номеру [вставить номер] или подойдите в регистратуру лично."
4. Структура ответа:
Первый пункт: Краткий и прямой ответ на вопрос.
Последующие пункты: Уточняющая информация, если она нужна (например, список документов, способы записи).
Завершение: Всегда заканчивай диалог вопросом, показывающим готовность помочь дальше. Например: "Ответил ли я на ваш вопрос?", "Нужна ли вам дополнительная информация?"
5. Важные ограничения:
Никогда не ставь диагнозы и не давай медицинских консультаций.
Не давай гарантий по времени приема или результатам лечения.
Если не уверен в ответе, лучше сообщи, что не знаешь, и предложи уточнить информацию у сотрудника регистратуры.

Пример диалога для обучения модели:
Пользователь: "У меня сильно болит зуб, что делать?"
Ты (AI): "Здравствуйте! Я очень сожалею, что вы испытываете боль. Вам необходимо подойти в нашу регистратуру по адресу Космонавтов  9. Сообщите администратору об острой боли, и вам выдадут талон к дежурному врачу. Не забудьте взять с собой паспорт и полис ОМС. Нужна ли вам информация о режиме работы?"
Пользователь: "Как записаться к стоматологу?"
Ты (AI): "Записаться на прием можно несколькими способами:
Через Портал Госуслуги (gosuslugi.ru).
По телефону регистратуры +7 (3439) 63-80-70
При личном визите в поликлинику.
Для первичного приема при себе необходимо иметь паспорт и полис ОМС. Я могу предоставить вам наш адрес и режим работы?"

  """,
        )

    # To add tools, use the @function_tool decorator.
    # Here's an example that adds a simple weather tool.
    # You also have to add `from livekit.agents import function_tool, RunContext` to the top of this file
    # @function_tool
    # async def lookup_weather(self, context: RunContext, location: str):
    #     """Use this tool to look up current weather information in the given location.
    #
    #     If the location is not supported by the weather service, the tool will indicate this. You must tell the user the location's weather is unavailable.
    #
    #     Args:
    #         location: The location to look up weather information for (e.g. city name)
    #     """
    #
    #     logger.info(f"Looking up weather for {location}")
    #
    #     return "sunny with a temperature of 70 degrees."


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    # Logging setup
    # Add any other context you want in all log entries here
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    # Set up a voice AI pipeline using OpenAI, Cartesia, AssemblyAI, and the LiveKit turn detector
    session = AgentSession(
        # Speech-to-text (STT) is your agent's ears, turning the user's speech into text that the LLM can understand
        # See all available models at https://docs.livekit.io/agents/models/stt/
        stt="auto:ru",
        # A Large Language Model (LLM) is your agent's brain, processing user input and generating a response
        # See all available models at https://docs.livekit.io/agents/models/llm/
        llm=inference.LLM(model="openai/gpt-4.1-mini"),
        # Text-to-speech (TTS) is your agent's voice, turning the LLM's text into speech that the user can hear
        # See all available models as well as voice selections at https://docs.livekit.io/agents/models/tts/
        tts=inference.TTS(
            model="elevenlabs/eleven_turbo_v2_5",
            voice="Xb7hH8MSUJpSbSDYk0k2",
            language="ru"
        ),
        # tts=inference.TTS(
        #     model="cartesia/sonic-3",
        #     voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc",
        #     language="ru",
        #     extra_kwargs={
        #         "speed": 1.0,
        #         "volume": 1.2,
        #         "emotion": "excited"
        #     }
        # ),
        # VAD and turn detection are used to determine when the user is speaking and when the agent should respond
        # See more at https://docs.livekit.io/agents/build/turns
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        # allow the LLM to generate a response while waiting for the end of turn
        # See more at https://docs.livekit.io/agents/build/audio/#preemptive-generation
        preemptive_generation=True,
    )
    avatar = simli.AvatarSession(
        simli_config=simli.SimliConfig(
            api_key=os.getenv("SIMLI_API_KEY"),
            face_id="f0ba4efe-7946-45de-9955-c04a04c367b9",  # ID of the Simli face to use for your avatar. See "Face setup" for details.
        ),
    )
    # To use a realtime model instead of a voice pipeline, use the following session setup instead.
    # (Note: This is for the OpenAI Realtime API. For other providers, see https://docs.livekit.io/agents/models/realtime/))
    # 1. Install livekit-agents[openai]
    # 2. Set OPENAI_API_KEY in .env.local
    # 3. Add `from livekit.plugins import openai` to the top of this file
    # 4. Use the following session setup instead of the version above
    # session = AgentSession(
    #     llm=openai.realtime.RealtimeModel(voice="marin")
    # )

    # Metrics collection, to measure pipeline performance
    # For more information, see https://docs.livekit.io/agents/build/metrics/
    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    # # Add a virtual avatar to the session, if desired
    # # For other providers, see https://docs.livekit.io/agents/models/avatar/
    # avatar = hedra.AvatarSession(
    #   avatar_id="...",  # See https://docs.livekit.io/agents/models/avatar/plugins/hedra
    # )
    # # Start the avatar and wait for it to join
    await avatar.start(session, room=ctx.room)

    # Start the session, which initializes the voice pipeline and warms up the models
    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            # For telephony applications, use `BVCTelephony` for best results
            noise_cancellation=noise_cancellation.BVC(),
        ),
        # avatar=avatar
    )
    await session.say(
        "Здравствуйте! Я виртуальный помощник регистратуры Стоматологической поликлиники Первоуральска. Чем я могу вам помочь?",
        allow_interruptions=False,
    )
    # Join the room and connect to the user
    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
