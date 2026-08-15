"""Manim scene for Episode 01: Lee-Carter mortality forecasting."""

from __future__ import annotations

import numpy as np
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Axes,
    Create,
    DashedVMobject,
    Dot,
    FadeIn,
    FadeOut,
    ImageMobject,
    LaggedStart,
    Line,
    Rectangle,
    Scene,
    Text,
    Transform,
    VGroup,
    VMobject,
    Write,
    config,
    linear,
)

from actuarial_math_visualized.model import (
    fit_lee_carter,
    forecast_period_index,
    illustrative_surface,
)

BG = "#0B0F14"
INK = "#F4F1EA"
MUTED = "#A9B0B8"
GRID = "#313943"
TEAL = "#2EC4B6"
AMBER = "#FFB000"
CORAL = "#FF5A5F"
BLUE = "#4D96FF"
FONT = "Segoe UI"

config.background_color = BG
config.frame_width = 8
config.frame_height = 10


def label(text: str, size: int, color: str = INK, weight: str = "NORMAL") -> Text:
    return Text(text, font=FONT, font_size=size, color=color, weight=weight)


def plotted_line(
    axes: Axes,
    x_values: np.ndarray,
    y_values: np.ndarray,
    color: str,
    width: float = 5,
) -> VMobject:
    points = [axes.c2p(float(x), float(y)) for x, y in zip(x_values, y_values, strict=True)]
    return VMobject().set_points_smoothly(points).set_stroke(color, width=width)


def heatmap_pixels(values: np.ndarray) -> np.ndarray:
    normalized = (values - values.min()) / (np.ptp(values) + 1e-12)
    normalized = np.flipud(normalized)
    red = 18 + 225 * normalized
    green = 52 + 145 * (1 - np.abs(2 * normalized - 1))
    blue = 150 + 80 * (1 - normalized)
    alpha = np.full_like(normalized, 255)
    return np.stack([red, green, blue, alpha], axis=-1).astype(np.uint8)


class LeeCarterVisualized(Scene):
    def construct(self) -> None:
        ages, years, log_rates = illustrative_surface()
        fit = fit_lee_carter(ages, years, log_rates)
        future_years, future_k = forecast_period_index(years, fit.k_t, horizon=20)

        credit = label("AMINE MANAI PRESENTS", 25, MUTED, "SEMIBOLD").set_y(0.35)
        credit_line = Line(LEFT * 1.25, RIGHT * 1.25, color=TEAL, stroke_width=3).next_to(
            credit, DOWN, buff=0.28
        )
        self.play(FadeIn(credit, shift=UP * 0.15), Create(credit_line), run_time=0.8)
        self.wait(0.7)

        series = label("ACTUARIAL MATH  /  01", 22, TEAL, "SEMIBOLD").to_edge(UP, buff=0.48)
        title = label("LEE-CARTER", 57, INK, "BOLD")
        subtitle = label("Mortality forecasting, visualized", 29, MUTED).next_to(
            title, DOWN, buff=0.22
        )
        title_group = VGroup(title, subtitle).move_to(UP * 0.1)
        self.play(
            FadeOut(credit),
            FadeOut(credit_line),
            FadeIn(series),
            FadeIn(title_group, shift=UP * 0.2),
            run_time=0.8,
        )
        self.wait(1.0)
        self.play(FadeOut(title_group), run_time=0.45)

        hook = label("Mortality is a surface:", 34, INK, "SEMIBOLD").set_y(3.45)
        hook_detail = label("one rate for every age and year", 27, MUTED).next_to(
            hook, DOWN, buff=0.2
        )
        pixels = heatmap_pixels(log_rates)
        heatmap = (
            ImageMobject(pixels)
            .stretch_to_fit_width(5.35)
            .stretch_to_fit_height(4.15)
            .set_y(-0.35)
        )
        heatmap_border = Rectangle(
            width=5.4,
            height=4.2,
            color=GRID,
            stroke_width=2,
        ).move_to(heatmap)
        age_axis = label("AGE  20  →  100", 22, MUTED).rotate(np.pi / 2).next_to(
            heatmap, LEFT, buff=0.22
        )
        year_axis = label("YEAR  1960  →  2020", 22, MUTED).next_to(
            heatmap, DOWN, buff=0.26
        )
        data_note = label("Illustrative mortality surface", 19, MUTED).next_to(
            year_axis, DOWN, buff=0.18
        )
        self.play(FadeIn(hook), FadeIn(hook_detail), run_time=0.6)
        self.play(
            FadeIn(heatmap),
            Create(heatmap_border),
            FadeIn(age_axis),
            FadeIn(year_axis),
            FadeIn(data_note),
            run_time=1.2,
        )
        self.wait(2.0)
        self.play(
            FadeOut(VGroup(hook, hook_detail, heatmap_border, age_axis, year_axis, data_note)),
            FadeOut(heatmap),
            run_time=0.55,
        )

        equation_title = VGroup(
            label("Lee-Carter compresses the surface", 29, INK, "SEMIBOLD"),
            label("into three moving parts", 25, MUTED),
        ).arrange(DOWN, buff=0.14)
        equation_title.set_y(3.15)
        equation = VGroup(
            label("log mₓ,ₜ =", 38, INK, "SEMIBOLD"),
            label("aₓ", 48, TEAL, "BOLD"),
            label("+", 38, INK),
            label("bₓ", 48, AMBER, "BOLD"),
            label("kₜ", 48, CORAL, "BOLD"),
            label("+ εₓ,ₜ", 38, MUTED),
        ).arrange(RIGHT, buff=0.13)
        equation.set_y(1.95)
        meanings = VGroup(
            VGroup(label("aₓ", 31, TEAL, "BOLD"), label("age pattern", 23, MUTED)).arrange(
                DOWN, buff=0.12
            ),
            VGroup(label("bₓ", 31, AMBER, "BOLD"), label("sensitivity", 23, MUTED)).arrange(
                DOWN, buff=0.12
            ),
            VGroup(label("kₜ", 31, CORAL, "BOLD"), label("time trend", 23, MUTED)).arrange(
                DOWN, buff=0.12
            ),
        ).arrange(RIGHT, buff=0.75)
        meanings.set_y(0.1)
        self.play(FadeIn(equation_title), Write(equation), run_time=1.1)
        self.play(
            LaggedStart(
                *(FadeIn(item, shift=UP * 0.1) for item in meanings),
                lag_ratio=0.18,
            ),
            run_time=1.0,
        )
        self.wait(1.5)
        self.play(FadeOut(VGroup(equation_title, equation, meanings)), run_time=0.55)

        component_name = label("aₓ", 54, TEAL, "BOLD").set_y(3.35)
        component_desc = label("The average mortality pattern by age", 28, INK).next_to(
            component_name, DOWN, buff=0.18
        )
        axes_a = Axes(
            x_range=[20, 100, 20],
            y_range=[-11, 0, 2],
            x_length=6.4,
            y_length=3.6,
            axis_config={"color": GRID, "stroke_width": 2, "include_ticks": True},
            tips=False,
        ).set_y(-0.45)
        line_a = plotted_line(axes_a, ages, fit.a_x, TEAL)
        x_age = label("age", 21, MUTED).next_to(axes_a, DOWN, buff=0.22)
        y_log = label("log mortality", 20, MUTED).rotate(np.pi / 2).next_to(
            axes_a, LEFT, buff=0.2
        )
        self.play(FadeIn(component_name), FadeIn(component_desc), FadeIn(axes_a), run_time=0.6)
        self.play(Create(line_a), run_time=1.25, rate_func=linear)
        self.play(FadeIn(x_age), FadeIn(y_log), run_time=0.35)
        self.wait(2.1)

        b_scaled = fit.b_x / fit.b_x.max()
        axes_b = Axes(
            x_range=[20, 100, 20],
            y_range=[0, 1.15, 0.25],
            x_length=6.4,
            y_length=3.6,
            axis_config={"color": GRID, "stroke_width": 2, "include_ticks": True},
            tips=False,
        ).set_y(-0.45)
        line_b = plotted_line(axes_b, ages, b_scaled, AMBER)
        new_name = label("bₓ", 54, AMBER, "BOLD").move_to(component_name)
        new_desc = label("Which ages move most with the trend", 28, INK).move_to(component_desc)
        y_sensitivity = label("relative sensitivity", 20, MUTED).rotate(np.pi / 2).next_to(
            axes_b, LEFT, buff=0.2
        )
        self.play(
            Transform(component_name, new_name),
            Transform(component_desc, new_desc),
            FadeOut(VGroup(axes_a, line_a, y_log)),
            FadeIn(axes_b),
            run_time=0.7,
        )
        self.play(Create(line_b), Transform(y_log, y_sensitivity), run_time=1.15, rate_func=linear)
        self.wait(2.0)

        full_k = np.concatenate([fit.k_t, future_k])
        padding = 0.08 * np.ptp(full_k)
        k_min = float(full_k.min() - padding)
        k_max = float(full_k.max() + padding)
        axes_k = Axes(
            x_range=[1960, 2040, 20],
            y_range=[k_min, k_max, max((k_max - k_min) / 4, 1)],
            x_length=6.4,
            y_length=3.6,
            axis_config={"color": GRID, "stroke_width": 2, "include_ticks": True},
            tips=False,
        ).set_y(-0.45)
        historical_k = plotted_line(axes_k, years, fit.k_t, CORAL)
        forecast_k_line = plotted_line(
            axes_k,
            np.concatenate([[years[-1]], future_years]),
            np.concatenate([[fit.k_t[-1]], future_k]),
            BLUE,
        )
        dashed_forecast = DashedVMobject(forecast_k_line, num_dashes=16)
        forecast_tag = label("forecast", 21, BLUE, "SEMIBOLD").next_to(
            axes_k.c2p(2030, future_k[9]), UP, buff=0.12
        )
        new_name_k = label("kₜ", 54, CORAL, "BOLD").move_to(component_name)
        new_desc_k = label("One index carries the long-run mortality trend", 27, INK).move_to(
            component_desc
        )
        y_index = label("period index", 20, MUTED).rotate(np.pi / 2).next_to(
            axes_k, LEFT, buff=0.2
        )
        x_year = label("year", 21, MUTED).move_to(x_age)
        self.play(
            Transform(component_name, new_name_k),
            Transform(component_desc, new_desc_k),
            Transform(x_age, x_year),
            FadeOut(VGroup(axes_b, line_b, y_log)),
            FadeIn(axes_k),
            run_time=0.7,
        )
        self.play(Create(historical_k), Transform(y_log, y_index), run_time=1.2, rate_func=linear)
        self.play(Create(dashed_forecast), FadeIn(forecast_tag), run_time=1.0)
        self.wait(2.3)
        self.play(
            FadeOut(
                VGroup(
                    component_name,
                    component_desc,
                    axes_k,
                    historical_k,
                    dashed_forecast,
                    forecast_tag,
                    x_age,
                    y_log,
                )
            ),
            run_time=0.55,
        )

        rebuild_title = label("Forecast kₜ, then rebuild mortality", 31, INK, "SEMIBOLD").set_y(
            3.35
        )
        curve_2020 = fit.mortality_curve(float(fit.k_t[-1]))
        curve_2040 = fit.mortality_curve(float(future_k[-1]))
        log10_2020 = np.log10(curve_2020)
        log10_2040 = np.log10(curve_2040)
        y_curve_min = float(min(log10_2020.min(), log10_2040.min()) - 0.15)
        y_curve_max = float(max(log10_2020.max(), log10_2040.max()) + 0.15)
        axes_curve = Axes(
            x_range=[20, 100, 20],
            y_range=[y_curve_min, y_curve_max, 1],
            x_length=6.4,
            y_length=3.8,
            axis_config={"color": GRID, "stroke_width": 2, "include_ticks": True},
            tips=False,
        ).set_y(-0.35)
        line_2020 = plotted_line(axes_curve, ages, log10_2020, MUTED, width=4)
        line_2040 = plotted_line(axes_curve, ages, log10_2040, BLUE, width=5)
        legend = VGroup(
            VGroup(
                Line(LEFT * 0.25, RIGHT * 0.25, color=MUTED, stroke_width=4),
                label("2020", 21, MUTED),
            ).arrange(RIGHT, buff=0.14),
            VGroup(
                Line(LEFT * 0.25, RIGHT * 0.25, color=BLUE, stroke_width=5),
                label("2040 projection", 21, BLUE),
            ).arrange(RIGHT, buff=0.14),
        ).arrange(RIGHT, buff=0.55)
        legend.next_to(axes_curve, DOWN, buff=0.28)
        axis_age = label("age", 21, MUTED).next_to(legend, DOWN, buff=0.18)
        age_65_index = int(np.where(ages == 65)[0][0])
        marker_line = Line(
            axes_curve.c2p(65, y_curve_min),
            axes_curve.c2p(65, y_curve_max),
            color=AMBER,
            stroke_width=2,
        ).set_opacity(0.65)
        marker_label = label("age 65", 20, AMBER, "SEMIBOLD").next_to(marker_line, UP, buff=0.08)
        marker_dots = VGroup(
            Dot(axes_curve.c2p(65, log10_2020[age_65_index]), color=MUTED, radius=0.07),
            Dot(axes_curve.c2p(65, log10_2040[age_65_index]), color=BLUE, radius=0.07),
        )
        self.play(FadeIn(rebuild_title), FadeIn(axes_curve), run_time=0.6)
        self.play(Create(line_2020), Create(line_2040), run_time=1.6, rate_func=linear)
        self.play(
            FadeIn(legend),
            FadeIn(axis_age),
            Create(marker_line),
            FadeIn(marker_label),
            FadeIn(marker_dots),
            run_time=0.8,
        )
        insight = VGroup(
            label("Lower projected mortality means", 24, INK),
            label("longer expected payment durations", 24, INK),
        ).arrange(DOWN, buff=0.1)
        insight.to_edge(DOWN, buff=0.36)
        self.play(FadeIn(insight, shift=UP * 0.1), run_time=0.5)
        self.wait(2.7)
        self.play(
            FadeOut(
                VGroup(
                    rebuild_title,
                    axes_curve,
                    line_2020,
                    line_2040,
                    legend,
                    axis_age,
                    marker_line,
                    marker_label,
                    marker_dots,
                    insight,
                )
            ),
            run_time=0.6,
        )

        bridge_title = label("The actuarial chain", 31, INK, "SEMIBOLD").set_y(3.25)
        mortality = label("Mortality forecast", 33, BLUE, "SEMIBOLD").set_y(1.75)
        survival = label("Survival probabilities", 33, TEAL, "SEMIBOLD").set_y(0.0)
        liabilities = label("Annuity liabilities", 33, AMBER, "SEMIBOLD").set_y(-1.75)
        arrow_one = Arrow(
            mortality.get_bottom() + DOWN * 0.12,
            survival.get_top() + UP * 0.12,
            color=GRID,
            stroke_width=4,
            buff=0.12,
        )
        arrow_two = Arrow(
            survival.get_bottom() + DOWN * 0.12,
            liabilities.get_top() + UP * 0.12,
            color=GRID,
            stroke_width=4,
            buff=0.12,
        )
        bridge_note = label(
            "A statistical trend becomes a financial assumption",
            25,
            MUTED,
        ).to_edge(DOWN, buff=0.62)
        self.play(FadeIn(bridge_title), FadeIn(mortality), run_time=0.6)
        self.play(Create(arrow_one), FadeIn(survival), run_time=0.8)
        self.play(Create(arrow_two), FadeIn(liabilities), run_time=0.8)
        self.play(FadeIn(bridge_note), run_time=0.4)
        self.wait(2.4)
        self.play(
            FadeOut(
                VGroup(
                    bridge_title,
                    mortality,
                    survival,
                    liabilities,
                    arrow_one,
                    arrow_two,
                    bridge_note,
                )
            ),
            FadeOut(series),
            run_time=0.55,
        )

        end_kicker = label("MODEL CHOICE MATTERS", 23, TEAL, "SEMIBOLD").set_y(2.05)
        end_title = label("Lee-Carter", 55, INK, "BOLD").set_y(0.95)
        end_copy = label("One interpretable baseline for longevity risk", 27, MUTED).set_y(0.22)
        end_rule = Line(LEFT * 2.45, RIGHT * 2.45, color=GRID, stroke_width=2).set_y(-0.55)
        author = label("AMINE MANAI", 27, INK, "SEMIBOLD").set_y(-1.25)
        role = label("Actuarial & Data Science", 22, MUTED).set_y(-1.7)
        repo = label("github.com/aminemanai2003/actuarial-math-visualized", 19, BLUE).set_y(-2.65)
        self.play(
            LaggedStart(
                FadeIn(end_kicker),
                FadeIn(end_title),
                FadeIn(end_copy),
                Create(end_rule),
                FadeIn(author),
                FadeIn(role),
                FadeIn(repo),
                lag_ratio=0.12,
            ),
            run_time=1.2,
        )
        self.wait(3.0)
