/*
  Mart model: top_repos_weekly

  What does this model do?
    Ranks repositories by total activity per week. Answers questions like:
    - Which repos were most active this week?
    - What are the trending repos by stars, forks, or PRs?
    - Who are the top contributors to trending repos?

  Why is this useful?
    1. For ML (M1): Weekly trends are features for the "breakout repo"
       predictor. A repo that jumps from rank #5000 to #50 in one week
       is a strong signal.
    2. For analytics: Leaderboards, trending pages, weekly digests.
    3. For interviews: Shows you can build time-windowed aggregations
       — a very common data engineering pattern.

  How does the week work?
    We use date_trunc('week', event_date) which gives us the Monday
    of that week. So all events from Mon-Sun get the same week_start.

  Materialization: TABLE (see dbt_project.yml)
*/

with daily as (
    select * from {{ ref('daily_repo_activity') }}
),

weekly_stats as (
    select
        -- Week grain
        date_trunc('week', event_date) as week_start,

        -- Repo identity
        repo_id,
        repo_full_name,
        repo_owner,
        repo_short_name,

        -- Aggregated activity over the week
        sum(total_events)   as total_events,
        sum(star_count)     as star_count,
        sum(fork_count)     as fork_count,
        sum(push_count)     as push_count,
        sum(pr_count)       as pr_count,
        sum(issue_count)    as issue_count,
        sum(comment_count)  as comment_count,
        sum(release_count)  as release_count,
        sum(total_commits)  as total_commits,

        -- Contributor breadth over the week
        max(unique_actors)  as peak_daily_actors,

        -- How many days was this repo active?
        count(distinct event_date) as active_days,

        -- Time span
        min(first_event_at) as first_event_at,
        max(last_event_at)  as last_event_at,

        -- Rank by total events within each week
        row_number() over (
            partition by date_trunc('week', event_date)
            order by sum(total_events) desc
        ) as weekly_rank,

        current_timestamp as built_at

    from daily
    group by
        date_trunc('week', event_date),
        repo_id,
        repo_full_name,
        repo_owner,
        repo_short_name
)

select * from weekly_stats
