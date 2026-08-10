"""Фінансові tools з Pydantic v2 схемами та валідацією."""

from __future__ import annotations

import json
import math
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator


class CompoundInterestInput(BaseModel):
    """Параметри для розрахунку складного відсотка."""

    model_config = ConfigDict(str_strip_whitespace=True)

    principal: float = Field(
        gt=0, description="Початкова сума інвестиції, більше 0")
    annual_rate: float = Field(
        description="Річна ставка у відсотках, наприклад 12 означає 12%")
    years: float = Field(gt=0, description="Тривалість інвестування у роках")
    compounds_per_year: int = Field(
        default=12,
        description="Кількість нарахувань відсотків на рік: 1, 2, 4, 12 або 365",
    )

    @field_validator("annual_rate")
    @classmethod
    def validate_rate(cls, value: float) -> float:
        if not 0 <= value <= 100:
            raise ValueError("Річна ставка повинна бути в діапазоні 0..100%")
        return value

    @field_validator("years")
    @classmethod
    def validate_years(cls, value: float) -> float:
        if value > 100:
            raise ValueError(
                "Період інвестування не може перевищувати 100 років")
        return value

    @field_validator("compounds_per_year")
    @classmethod
    def validate_compounding(cls, value: int) -> int:
        allowed = {1, 2, 4, 12, 365}
        if value not in allowed:
            raise ValueError(
                "compounds_per_year має бути одним із: 1, 2, 4, 12, 365")
        return value


@tool(args_schema=CompoundInterestInput)
def calculate_compound_interest(
    principal: float,
    annual_rate: float,
    years: float,
    compounds_per_year: int = 12,
) -> str:
    """Розрахувати майбутню вартість одноразової інвестиції зі складним відсотком.

    Використовуйте tool, коли користувач питає, скільки стане певна початкова
    сума через N років за заданої річної ставки. Не використовуйте для кредиту
    або для задачі з регулярними щомісячними внесками.

    Returns:
        JSON-рядок з майбутньою вартістю, прибутком і вхідними параметрами.
    """
    rate = annual_rate / 100
    future_value = principal * \
        (1 + rate / compounds_per_year) ** (compounds_per_year * years)
    profit = future_value - principal
    return json.dumps(
        {
            "principal": round(principal, 2),
            "annual_rate_percent": annual_rate,
            "years": years,
            "compounds_per_year": compounds_per_year,
            "future_value": round(future_value, 2),
            "profit": round(profit, 2),
        },
        ensure_ascii=False,
    )


class LoanPaymentInput(BaseModel):
    """Параметри для ануїтетного кредиту."""

    model_config = ConfigDict(str_strip_whitespace=True)

    principal: float = Field(gt=0, description="Сума кредиту, більше 0")
    annual_rate: float = Field(description="Річна кредитна ставка у відсотках")
    years: float = Field(gt=0, description="Строк кредиту у роках")
    payments_per_year: int = Field(
        default=12,
        description="Кількість платежів на рік: 12, 24 або 52",
    )


    @field_validator("payments_per_year")
    @classmethod
    def validate_payments_per_year(cls, value: int) -> int:
        if value not in {12, 24, 52}:
            raise ValueError(
                "Кількість платежів на рік повинна бути 12, 24 або 52")
        return value

    @field_validator("annual_rate")
    @classmethod
    def validate_rate(cls, value: float) -> float:
        if not 0 <= value <= 100:
            raise ValueError(
                "Кредитна ставка повинна бути в діапазоні 0..100%")
        return value

    @field_validator("years")
    @classmethod
    def validate_years(cls, value: float) -> float:
        if value > 50:
            raise ValueError("Строк кредиту не може перевищувати 50 років")
        return value


@tool(args_schema=LoanPaymentInput)
def calculate_loan_payment(
    principal: float,
    annual_rate: float,
    years: float,
    payments_per_year: int = 12,
) -> str:
    """Розрахувати ануїтетний платіж, загальну виплату та переплату за кредитом.

    Використовуйте tool для іпотеки, автокредиту чи іншого кредиту з фіксованою
    ставкою та рівними періодичними платежами. Для інвестицій цей tool не підходить.

    Returns:
        JSON-рядок з розміром платежу, загальною виплатою та переплатою.
    """
    total_payments = int(round(years * payments_per_year))
    periodic_rate = annual_rate / 100 / payments_per_year

    if periodic_rate == 0:
        payment = principal / total_payments
    else:
        factor = (1 + periodic_rate) ** total_payments
        payment = principal * periodic_rate * factor / (factor - 1)

    total_paid = payment * total_payments
    return json.dumps(
        {
            "principal": round(principal, 2),
            "annual_rate_percent": annual_rate,
            "years": years,
            "payment": round(payment, 2),
            "payment_frequency_per_year": payments_per_year,
            "total_paid": round(total_paid, 2),
            "overpayment": round(total_paid - principal, 2),
        },
        ensure_ascii=False,
    )


class SavingsGoalInput(BaseModel):
    """Параметри для розрахунку регулярного внеску до фінансової цілі."""

    model_config = ConfigDict(str_strip_whitespace=True)

    target_amount: float = Field(
        gt=0, description="Бажана сума у кінці періоду")
    current_amount: float = Field(
        ge=0, description="Сума, яка вже накопичена зараз")
    annual_rate: float = Field(
        description="Очікувана річна дохідність у відсотках")
    years: float = Field(gt=0, description="Час до фінансової цілі у роках")

    @field_validator("annual_rate")
    @classmethod
    def validate_rate(cls, value: float) -> float:
        if not 0 <= value <= 50:
            raise ValueError(
                "Для планування цілі ставка повинна бути в діапазоні 0..50%")
        return value

    @field_validator("years")
    @classmethod
    def validate_years(cls, value: float) -> float:
        if value > 80:
            raise ValueError("Період до цілі не може перевищувати 80 років")
        return value

    @field_validator("current_amount")
    @classmethod
    def validate_current_amount(cls, value: float, info) -> float:
        # Перехресна перевірка target виконується нижче у tool, бо порядок полів
        # та часткові дані від LLM можуть відрізнятися.
        return value


@tool(args_schema=SavingsGoalInput)
def calculate_savings_goal(
    target_amount: float,
    current_amount: float,
    annual_rate: float,
    years: float,
) -> str:
    """Розрахувати потрібний щомісячний внесок для досягнення фінансової цілі.

    Використовуйте tool, коли є цільова сума, вже накопичений капітал, строк і
    очікувана дохідність. Припускається внесок наприкінці кожного місяця.

    Returns:
        JSON-рядок із потрібним щомісячним внеском та прогнозом накопичень.
    """
    if current_amount >= target_amount:
        raise ValueError("Поточна сума вже дорівнює або перевищує цільову")

    months = max(1, int(round(years * 12)))
    monthly_rate = annual_rate / 100 / 12
    grown_current = current_amount * (1 + monthly_rate) ** months
    gap = target_amount - grown_current

    if gap <= 0:
        monthly_contribution = 0.0
    elif monthly_rate == 0:
        monthly_contribution = gap / months
    else:
        annuity_factor = ((1 + monthly_rate) ** months - 1) / monthly_rate
        monthly_contribution = gap / annuity_factor

    total_contributions = monthly_contribution * months
    return json.dumps(
        {
            "target_amount": round(target_amount, 2),
            "current_amount": round(current_amount, 2),
            "annual_rate_percent": annual_rate,
            "years": years,
            "months": months,
            "required_monthly_contribution": round(monthly_contribution, 2),
            "total_new_contributions": round(total_contributions, 2),
        },
        ensure_ascii=False,
    )


class BudgetAllocationInput(BaseModel):
    """Параметри для оцінки місячного бюджету."""

    model_config = ConfigDict(str_strip_whitespace=True)

    monthly_income: float = Field(
        gt=0, description="Чистий місячний дохід після податків")
    fixed_expenses: float = Field(
        ge=0, description="Обов'язкові місячні витрати")
    desired_savings_rate: float = Field(
        default=20,
        description="Бажана частка доходу для заощаджень у відсотках",
    )

    @field_validator("desired_savings_rate")
    @classmethod
    def validate_savings_rate(cls, value: float) -> float:
        if not 0 <= value <= 90:
            raise ValueError(
                "Бажана частка заощаджень повинна бути в діапазоні 0..90%")
        return value

    @field_validator("fixed_expenses")
    @classmethod
    def validate_expenses(cls, value: float) -> float:
        if value > 1_000_000_000:
            raise ValueError("fixed_expenses виглядає нереалістично великим")
        return value


@tool(args_schema=BudgetAllocationInput)
def analyze_monthly_budget(
    monthly_income: float,
    fixed_expenses: float,
    desired_savings_rate: float = 20,
) -> str:
    """Оцінити місячний бюджет: залишок, бажані заощадження та доступні змінні витрати.

    Використовуйте tool, коли користувач надає місячний дохід і обов'язкові
    витрати та хоче зрозуміти, скільки реально може заощаджувати або витрачати.

    Returns:
        JSON-рядок з бюджетними показниками та попередженням про дефіцит, якщо він є.
    """
    if fixed_expenses > monthly_income:
        status = "deficit"
    else:
        status = "ok"

    desired_savings = monthly_income * desired_savings_rate / 100
    after_fixed = monthly_income - fixed_expenses
    flexible_after_savings = after_fixed - desired_savings

    return json.dumps(
        {
            "monthly_income": round(monthly_income, 2),
            "fixed_expenses": round(fixed_expenses, 2),
            "after_fixed_expenses": round(after_fixed, 2),
            "desired_savings_rate_percent": desired_savings_rate,
            "desired_savings": round(desired_savings, 2),
            "flexible_after_savings": round(flexible_after_savings, 2),
            "status": status,
        },
        ensure_ascii=False,
    )


FINANCE_TOOLS = [
    calculate_compound_interest,
    calculate_loan_payment,
    calculate_savings_goal,
    analyze_monthly_budget,
]
TOOL_BY_NAME = {tool_.name: tool_ for tool_ in FINANCE_TOOLS}
