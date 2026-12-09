-- Book equity is usable as a denominator, or it is not, and the two reasons
-- it is not are different from each other.
--
-- Three claims, each one a way this has already been got wrong:
--
-- 1. |ROE| above 200% means the equity has been bought back or written down
--    to almost nothing, not that the business is that profitable. GoDaddy
--    carries $0.01B of equity on $0.91B of earnings — 13,587%, arithmetically
--    correct and worth nothing. Winsorizing makes it worse: the name then
--    merely looks excellent and ranks on a quality score it has not earned.
--
-- 2. A share of assets cannot settle it on its own. Insurers carry 3-4% of
--    assets as equity with ordinary returns, while Mettler-Toledo's 2.1% came
--    with an ROE of 1,203%. So the assets rule and the earnings rule are both
--    needed, and neither subsumes the other.
--
-- 3. Missing assets must not take the ratio with them. `equity > 0.01 *
--    assets` evaluates to NULL rather than true when assets are absent, so
--    the CASE fell through and dropped ROE for every filer whose assets had
--    not been ingested — a coverage hole dressed up as a quality judgement.
--    This is the one the structural tests never saw: it was found by widening
--    the parity check to compare ROE at all.

with offenders as (

    -- Rule 1 inverted: a surviving ROE that should have been withheld.
    select
        ticker,
        'roe kept despite |ROE| > 200%' as problem,
        return_on_equity                as value
    from {{ ref('fct_factor_inputs_pit') }}
    where return_on_equity is not null
      and abs(return_on_equity) > 2.0

    union all

    -- Rule 1, the other direction: withheld when it should have survived.
    select
        ticker,
        'roe withheld despite being usable',
        return_on_equity
    from {{ ref('fct_factor_inputs_pit') }}
    where return_on_equity is null
      and equity > 0
      and ttm_net_income is not null
      and abs(ttm_net_income) <= 2.0 * equity
      and (assets is null or assets <= 0 or equity / assets >= 0.01)

    union all

    -- Rule 3: equity positive, assets unknown, earnings modest — the ratio is
    -- computable and must be present.
    select
        ticker,
        'roe dropped only because assets are missing',
        return_on_equity
    from {{ ref('fct_factor_inputs_pit') }}
    where assets is null
      and equity > 0
      and ttm_net_income is not null
      and abs(ttm_net_income) <= 2.0 * equity
      and return_on_equity is null

)

select * from offenders
