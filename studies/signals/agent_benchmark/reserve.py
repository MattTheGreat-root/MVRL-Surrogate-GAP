from benchmark import run
if __name__=='__main__':
    for correction in (False,True):
        run('reserve_corrected' if correction else 'reserve_raw',256,824011,correction)
