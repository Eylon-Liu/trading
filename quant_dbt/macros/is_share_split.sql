{#
    True for a real stock split, false for a spin-off the price provider
    recorded as one.

    Yahoo prices a spin-off like a split: it divides every earlier close by
    the old price over the price left after the distribution, and files that
    factor in the split table. Corteva's seed separation arrived as 6665:1000,
    GE Vernova's as 1253:1000. No share count changed — holders kept their
    shares and received the new company's — so scaling a share count by that
    factor invents shares that never existed. Corteva's 667M became 4.45B: the
    market capitalisation of the company before the business left.

    The discriminator is that a split is *declared* in small whole numbers —
    4:1, 3:2, 1:8, a 21:20 stock dividend — so in lowest terms one side of it
    is small. A spin-off factor is whatever the price ratio happened to be.

    Python reaches that with Fraction(ratio).limit_denominator(10000) and
    min(numerator, denominator) <= 20. There is no Fraction in SQL, but the
    test does not need one: min(p, q) <= 20 says either q <= 20, which means
    ratio * q lands on an integer for some q in 1..20, or p <= 20, which means
    p / ratio does. Twenty multiplications and twenty divisions decide it, and
    the result matches limit_denominator for every ratio a split table holds.
    (quant_dbt/scripts/validate_is_share_split.py checks that claim against
    the Python itself rather than asserting it here.)

    The tolerance has to be tight. 6.665 * 3 = 19.995 is only 0.005 from an
    integer, so a loose epsilon would read Corteva as a 3-for-20 split and
    reintroduce exactly the bug this exists to stop.
#}

{#
    Written as a subquery over generate_series rather than a list lambda:
    DuckDB 2.0 deprecated the `->` arrow, and a plain EXISTS says the same
    thing without betting on which lambda spelling the installed version
    accepts.
#}

{% macro is_share_split(ratio) %}
    (
        {{ ratio }} is not null
        and isfinite({{ ratio }})
        and {{ ratio }} > 0
        and exists (
            select 1
            from generate_series(1, 20) as _split_k(k)
            where abs({{ ratio }} * _split_k.k
                      - round({{ ratio }} * _split_k.k)) < 1e-6
               or abs(_split_k.k / {{ ratio }}
                      - round(_split_k.k / {{ ratio }})) < 1e-6
        )
    )
{% endmacro %}
