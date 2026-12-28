PLOTLY_RENDERER=svg uv run --with nbconvert --with kaleido \
    jupyter-nbconvert --to notebook --execute --inplace small_group_voting.ipynb
