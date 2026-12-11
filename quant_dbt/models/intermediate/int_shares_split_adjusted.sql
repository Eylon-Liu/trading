-- Step 6: put share counts on the same basis as prices, and refuse the ones
-- that cannot be put on any basis at all.
--
-- Price history is restated after every split, so a 2018 bar is quoted in
-- today's shares. SEC share counts are not restated — they are whatever was
-- filed at the time. Multiplying one by the other understates the market cap
-- of any company that has since split, by exactly the split ratio.
--
-- Lam Research showed a $3.1B market cap in January 2018 against ~$30B actual:
-- a 66% earnings yield and a P/E of 1.5, which made it the top-ranked name in
-- every valuation strategy at every historical date.
--
-- Three rules, each from a different way of getting it wrong:
--
-- 1. Only events dated after the count was FILED and at or before as_of. A
--    split the filer had not yet seen cannot be baked into the number they
--    reported; one that has not happened yet as of the evaluation date is not
--    knowable, and applying it is look-ahead wearing a unit-conversion costume.
--
-- 2. Only real splits. The price provider files spin-offs in the split table
--    too — Corteva's seed separation as 6665:1000 — but no share count
--    changed, so scaling by it invents shares. See the is_share_split macro.
--    This model previously applied every ratio, which turned Corteva's 667M
--    shares into 4.45B: the market cap of the company before the business left.
--
-- 3. A spin-off factor below 1 has a reverse split folded into it, and the
--    ratio alone does not say how many shares that left. Honeywell's 0.9535
--    was a 1-for-2 reverse split and a spin-off of about half the company.
--    The count is dropped rather than adjusted, so the market cap is missing
--    until a post-event filing states the new one — missing being the honest
--    answer, and wrong by a factor of two not being.
--
-- The staleness guard is separate and equally necessary. Exxon stopped filing
-- the diluted share tag in 2013, so the most recent value on file stayed
-- frozen for twelve years while the company kept buying back stock. "Most
-- recent" and "current" are not the same claim.

{% set max_share_age_days = 500 %}

with share_facts as (

    select ticker, concept, period_end, filed, val
    from {{ ref('int_facts_deduped') }}
    where concept in ('shares_diluted', 'shares_basic', 'shares_outstanding')

),

with_events as (

    select
        share_facts.*,

        date_diff('day', share_facts.filed, {{ as_of_date() }})
            as filing_age_days,

        coalesce(
            (
                select product(splits.ratio)
                from {{ ref('int_split_events') }} as splits
                where splits.ticker = share_facts.ticker
                  and splits.date   > share_facts.filed
                  and {{ pit_gate('splits.date') }}
                  and splits.is_share_split
            ),
            1.0
        ) as split_factor,

        exists (
            select 1
            from {{ ref('int_split_events') }} as splits
            where splits.ticker = share_facts.ticker
              and splits.date   > share_facts.filed
              and {{ pit_gate('splits.date') }}
              and splits.leaves_unknown_basis
        ) as unknown_basis

    from share_facts

)

select
    *,
    case
        when filing_age_days > {{ max_share_age_days }} then null
        when unknown_basis                             then null
        else val * split_factor
    end as shares_adjusted
from with_events
