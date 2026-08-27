def hsl_to_hsv(h, s, l):
    """
    h: 0-360
    s: 0-100
    l: 0-100

    returns:
    h: 0-360
    s: 0-100
    v: 0-100
    """

    s /= 100.0
    l /= 100.0

    v = l + s * min(l, 1 - l)

    if v == 0:
        hsv_s = 0
    else:
        hsv_s = 2 * (1 - l / v)

    return (
        h,
        hsv_s * 100,
        v * 100
    )