import os 
from anthropic import Anthropic
from dotenv import load_dotenv

# Короче, загружаем переменное окружения с ключом Claude 

load_dotenv()

class SearcherAgent:

# Матвей, забей хер на текст,он нужен для системного промта для Claude   
    """
    ai_поисковик: Собирает и структурирует факты.
    В будущем сюда будет подключен RAG (поиск по базе PostgreSQL/PDF).
    """
    def __init__(self):
        self.client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self.model = "claude-3-5-sonnet-20241022"

# Матвей, забей хер на текст,он нужен для системного промта для Claude
    
        self.system_prompt = (
            "Ты — ai_поисковик, строгий аналитический агент. Твоя задача — "
            "собрать ключевые тезисы для дипломной работы. "
            "Отвечай СТРОГО в виде структурированного списка фактов без "
            "вводных и заключительных слов. Никаких 'Вот ваш план'. Только факты."
        )

    def extract_facts(self, topic: str, context: str = "") -> str:
        """
        topic: тема главы
        context: сюда в будущем пойдет текст из RAG (найденная литература)
        """
        user_prompt = f"Подготовь научные тезисы для главы на тему: '{topic}'.\n"
        if context:
            user_prompt += f"Используй строго эти источники:\n{context}"

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2000,
                temperature=0.2, # Низкая температура, чтобы агент не фантазировал
                system=self.system_prompt,
                messages=[{"role": "user", "content": user_prompt}]
            )
            return response.content[0].text
        except Exception as e:
            return f"ERROR: Ошибка ai_поисковика: {e}"


class WriterAgent:
    """
    ai_текстовик: Пишет финальный академический текст на основе фактов.
    """
    def __init__(self):
        self.client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self.model = "claude-3-5-sonnet-20241022"

# Матвей, забей хер на текст,он нужен для системного промта для Claude

        self.system_prompt = (
            "Ты — ai_текстовик. Твоя задача — писать главы дипломной работы "
            "строго по ГОСТу. Используй научный, обезличенный стиль (без 'мы', 'я'). "
            "Не придумывай факты: опирайся только на те тезисы, которые тебе передали. "
            "Текст должен быть связным, глубоким и логически выстроенным."
        )

    def generate_chapter(self, chapter_title: str, facts: str) -> str:
        """
        chapter_title: Название главы
        facts: Структурированный текст, который вернул SearcherAgent
        """
        user_prompt = (
            f"Напиши текст для главы: '{chapter_title}'.\n\n"
            f"Опирайся строго на следующие тезисы:\n{facts}"
        )

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4000,
                temperature=0.5, # Температура чуть выше для красивого слога
                system=self.system_prompt,
                messages=[{"role": "user", "content": user_prompt}]
            )
            return response.content[0].text
        except Exception as e:
            return f"ERROR: Ошибка ai_текстовика: {e}"


# ==========================================
# БЛОК ТЕСТИРОВАНИЯ (Проверка работы агентов, и секция 1 Матвей!!!)
# ==========================================
if __name__ == "__main__":
    print(" Запуск пайплайна агентов...\n")
    
    # 1. Инициализация
    searcher = SearcherAgent()
    writer = WriterAgent()
    
    test_topic = "Роль брокеров сообщений в микросервисной архитектуре"
    
    # 2. Тестируем Поисковика
    print(f" [1/2] ai_поисковик собирает факты по теме: '{test_topic}'...")
    facts = searcher.extract_facts(topic=test_topic)
    
    if facts.startswith("ERROR"):
        print(" Поисковик упал. Проверь ключ API или интернет.")
        print(facts)
        exit()
        
    print("\n Факты собраны. Превью (первые 200 символов):")
    print("-" * 40)
    print(facts[:200] + "...\n")
    print("-" * 40)
    
    # 3. Тестируем Текстовика
    print("[2/2] ai_текстовик пишет главу на основе этих фактов...")
    final_text = writer.generate_chapter(chapter_title=test_topic, facts=facts)

    if final_text.startswith("ERROR"):
        print(" Текстовик упал.")
        print(final_text)
        exit()
        
    print("\n Глава готова!\n")
    print("=" * 50)
    print(final_text)
    print("=" * 50)
        
