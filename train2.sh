python train.py -s ../ref-gaussian/data/real_play/bell -m output/real_play08/bell --test_iterations 2000 5000 20000 30000 --eval
python train.py -s ../ref-gaussian/data/real_play/chrome -m output/real_play08/chrome --test_iterations 2000 5000 20000 30000  --eval
python train.py -s ../ref-gaussian/data/real_play/pot -m output/real_play08/pot --test_iterations 2000 5000 20000 30000  --eval
python train.py -s ../ref-gaussian/data/real50/bell -m output/real50_rgb_uc08/bell --test_iterations 2000 5000 20000 30000 --eval
python train.py -s ../ref-gaussian/data/real50/chrome -m output/real50_rgb_uc08/chrome --test_iterations 2000 5000 20000 30000 --eval
python train.py -s ../ref-gaussian/data/real50/pot -m output/real50_rgb_uc08/pot --test_iterations 2000 5000 7000 10000 12000 20000 30000 --eval 
