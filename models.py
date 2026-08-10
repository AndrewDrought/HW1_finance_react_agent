"""Pydantic-моделі результатів агента."""

from pydantic import BaseModel, Field, field_validator


class FinalAnswer(BaseModel):
    """Структурована фінальна відповідь ReAct-агента."""

    answer: str = Field(description="Коротка й практична відповідь користувачу українською мовою")
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Впевненість у відповіді від 0.0 до 1.0",
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Назви tools, результати яких були використані у відповіді",
    )
    calculations: list[str] = Field(
        default_factory=list,
        description="Ключові числові розрахунки або проміжні результати",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Важливі застереження, припущення або повідомлення safety-механізмів",
    )

    @field_validator("answer")
    @classmethod
    def answer_not_empty(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3:
            raise ValueError("Відповідь повинна містити щонайменше 3 символи")
        return value
