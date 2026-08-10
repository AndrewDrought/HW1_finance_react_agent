"""Unit tests для кожного financial tool."""

import json

import pytest
from pydantic import ValidationError

from tools import (
    BudgetAllocationInput,
    CompoundInterestInput,
    LoanPaymentInput,
    SavingsGoalInput,
    analyze_monthly_budget,
    calculate_compound_interest,
    calculate_loan_payment,
    calculate_savings_goal,
)


def test_compound_interest_success():
    data = json.loads(calculate_compound_interest.invoke({
        "principal": 10000,
        "annual_rate": 12,
        "years": 5,
        "compounds_per_year": 12,
    }))
    assert 18160 < data["future_value"] < 18180


def test_compound_interest_validation():
    with pytest.raises(ValidationError):
        CompoundInterestInput(principal=-1, annual_rate=12, years=5, compounds_per_year=12)


def test_loan_payment_success_and_validation():
    data = json.loads(calculate_loan_payment.invoke({
        "principal": 500000,
        "annual_rate": 18,
        "years": 5,
        "payments_per_year": 12,
    }))
    assert data["payment"] > 0
    with pytest.raises(ValidationError):
        LoanPaymentInput(principal=500000, annual_rate=101, years=5, payments_per_year=12)


def test_savings_goal_success_and_validation():
    data = json.loads(calculate_savings_goal.invoke({
        "target_amount": 300000,
        "current_amount": 100000,
        "annual_rate": 8,
        "years": 3,
    }))
    assert data["required_monthly_contribution"] > 0
    with pytest.raises(ValidationError):
        SavingsGoalInput(target_amount=300000, current_amount=100000, annual_rate=80, years=3)


def test_budget_success_and_validation():
    data = json.loads(analyze_monthly_budget.invoke({
        "monthly_income": 60000,
        "fixed_expenses": 35000,
        "desired_savings_rate": 20,
    }))
    assert data["after_fixed_expenses"] == 25000
    with pytest.raises(ValidationError):
        BudgetAllocationInput(monthly_income=60000, fixed_expenses=35000, desired_savings_rate=95)
