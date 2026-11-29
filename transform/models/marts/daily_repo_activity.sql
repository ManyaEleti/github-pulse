/*
  Mart model: daily_repo_activity

  What does this model do?
    Aggregates events per repo per day — answers questions like:
    - How many stars did this repo get today?
    - How many pull requests were opened?
    - How many unique contributors pushed code?
    - What's the total commit count?

  Why is this useful?
    1. For ML (M1): These daily aggregates become FEATURES for the
       "predict repo breakout" model. A repo getting 50 stars/day
       when it usually gets 2 is a signal.
    2. For analytics: "Show me the top repos this week" is a simple
       query on this table.
    3. For interviews: You can explain star schema design — this is
       a FACT TABLE (events measured per day per repo).

  Materialization: TABLE (see dbt_project.yml)
    Mart models are tables because they aggregate millions of rows
    into summaries. Re-computing this every query would be slow.
    As a table, the aggregation runs once and results are stored.

  What is ref()?
    dbt's way of referencing another model. ref('stg_events')
    means "use the stg_events model." dbt automatically:
    1. Runs stg_events BEFORE this model (dependency order)
    2. Resolves the correct schema/table name
    3. Tracks the lineage (stg_events → daily_repo_activity)
*/

with events as (
    select * from {{ ref('stg_events') }}
),

daily_stats as (
    select
        -- Grain: one row per repo per day
        event_date,
        repo_id,
        repo_full_name,
        repo_owner,
        repo_short_name,

        -- Activity counts by event type
        count(*) as total_events,
        count(case when event_type = 'WatchEvent' then 1 end) as star_count,
        count(case when event_type = 'ForkEvent' then 1 end) as fork_count,
        count(case when event_type = 'PushEvent' then 1 end) as push_count,
        count(case when event_type = 'PullRequestEvent' then 1 end) as pr_count,
        count(case when event_type = 'IssuesEvent' then 1 end) as issue_count,
        count(case when event_type = 'IssueCommentEvent' then 1 end) as comment_count,
        count(case when event_type = 'ReleaseEvent' then 1 end) as release_count,

        -- Contributor metrics
        count(distinct actor_id) as unique_actors,
        count(distinct case when event_type = 'PushEvent' then actor_id end) as unique_pushers,

        -- Commit volume (PushEvents only)
        coalesce(sum(case when event_type = 'PushEvent' then commit_count end), 0) as total_commits,

        -- Time span of activity
        min(event_timestamp) as first_event_at,
        max(event_timestamp) as last_event_at,

        -- Metadata
        current_timestamp as built_at

    from events
    group by
        event_date,
        repo_id,
        repo_full_name,
        repo_owner,
        repo_short_name
)

select * from daily_stats
