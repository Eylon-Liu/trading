-- The consumable table: one row per ticker, as of a single date.
--
-- Everything here was knowable on `as_of`. Change the `as_of` var and the
-- whole table moves to what was visible then — restatements disappear,
-- unfiled quarters vanish, splits stop applying. That is the property the
-- pipeline exists to guarantee, and tests/assert_no_lookahead_in_pit_mart.sql
-- asserts it rather than trusting it.
--
-- Ratios are computed here rather than left to the consumer so the guards
-- travel with them. A denominator near zero produces a number that is
-- arithmetically correct and economically meaningless — GoDaddy's sliver of
-- positive equity yields a 13,587% return on it — and the guard belongs with
-- the definition, not in whatever reads it next.

with ttm as (

    select
        ticker,
        max(case when concept = 'revenue'    then ttm_val end) as ttm_revenue,
        max(case when concept = 'net_income' then ttm_val end) as ttm_net_income,
        max(last_filed)      as last_fact_filed,
        max(last_period_end) as last_period_end
    from {{ ref('int_ttm_fundamentals') }}
    group by ticker

),

stocks as (

    select
        ticker,
        max(case when concept = 'equity' then val end) as equity,
        max(case when concept = 'assets' then val end) as assets
    from {{ ref('int_latest_stocks') }}
    group by ticker

),

shares as (

    select ticker, shares_adjusted, split_factor
    from {{ ref('int_shares_split_adjusted') }}
    where concept = 'shares_diluted'

),

latest_price as (

    select ticker, raw_close, adj_close, date as price_date
    from {{ ref('int_adjusted_prices') }}
    qualify row_number() over (partition by ticker order by date desc) = 1

),

joined as (

    select
        securities.ticker,
        {{ as_of_date() }} as as_of,
        securities.name,
        securities.sector,

        ttm.ttm_revenue,
        ttm.ttm_net_income,
        stocks.equity,
        stocks.assets,
        shares.shares_adjusted  as shares_diluted,
        shares.split_factor,
        latest_price.raw_close,
        latest_price.price_date,

        -- Raw close, split-adjusted shares. Both halves are load-bearing; see
        -- int_shares_split_adjusted.
        latest_price.raw_close * shares.shares_adjusted as market_cap,

        ttm.last_fact_filed,
        ttm.last_period_end

    from {{ ref('stg_securities') }} as securities
    left join ttm          on ttm.ticker          = securities.ticker
    left join stocks       on stocks.ticker       = securities.ticker
    left join shares       on shares.ticker       = securities.ticker
    left join latest_price on latest_price.ticker = securities.ticker

)

select
    *,

    -- Earnings yield, not dollar EPS: trailing EPS of $10 says nothing about
    -- cheapness without a price attached, and is not comparable across names.
    ttm_net_income / nullif(market_cap, 0) as earnings_yield,

    ttm_net_income / nullif(ttm_revenue, 0) as net_margin,

    -- Two separate ways book equity stops being a usable denominator, and a
    -- third way the SQL used to get it wrong.
    --
    -- Below 1% of assets it is a rounding artefact rather than a capital base.
    -- But a share of assets alone cannot settle it: insurers carry 3-4% with
    -- ordinary returns, while Mettler-Toledo's 2.1% came with an ROE of
    -- 1,203%. So the second rule looks at earnings instead — |ROE| above 200%
    -- means the equity has been bought back or written down to almost
    -- nothing, not that the business is that profitable. GoDaddy carries
    -- $0.01B of equity on $0.91B of earnings: 13,587%, arithmetically correct
    -- and worth nothing to a reader. Winsorizing makes it worse, not better,
    -- because the name then merely looks excellent and ranks on a quality
    -- score it has not earned.
    --
    -- The ordering of the WHEN branches is the third rule, and it is the one
    -- this model had wrong. `equity > 0.01 * assets` is NULL when assets are
    -- missing, not true, so the whole CASE fell through to NULL and dropped
    -- the ratio for every filer whose assets had not been ingested. The
    -- assets test only applies when there are assets to test against.
    case
        when equity is null or equity <= 0
            then null
        when assets is not null and assets > 0 and equity / assets < 0.01
            then null
        when ttm_net_income is not null and abs(ttm_net_income) > 2.0 * equity
            then null
        else ttm_net_income / equity
    end as return_on_equity

from joined
