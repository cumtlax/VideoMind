def sample(times, limit):
    if len(times) <= limit:
        return times
    if limit == 1:
        return [times[len(times)//2]]
    return [times[round(i*(len(times)-1)/(limit-1))] for i in range(limit)]
