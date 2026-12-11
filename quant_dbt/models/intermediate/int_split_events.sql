-- Split events, with each one classified as a real split or a spin-off.
--
-- The price provider files both in the same table and calls both splits, but
-- they mean opposite things for a share count: a split changes it, a spin-off
-- does not. Classifying once, here, keeps that judgement in one place and out
-- of the models that consume it — and makes it testable on its own, which the
-- same expression repeated inside three correlated subqueries would not be.
--
-- See the is_share_split macro for why small whole numbers are the
-- discriminator, and scripts/validate_is_share_split.py for the check that
-- the SQL agrees with the Python it was translated from.

select
    ticker,
    date,
    ratio,

    {{ is_share_split('ratio') }} as is_share_split,

    -- A spin-off factor below 1 has a reverse split folded into it, and the
    -- ratio alone cannot say how many shares that left. Honeywell's 0.9535
    -- was a 1-for-2 reverse split and a spin-off of about half the company.
    -- Counts filed before such an event cannot be put on any basis at all.
    (
        not {{ is_share_split('ratio') }}
        and ratio < 1
    ) as leaves_unknown_basis

from {{ ref('stg_splits') }}
