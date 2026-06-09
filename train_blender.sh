# python train.py -s ../mount1/marigold/pcc_pot4 -m output/pcc_pot_wouc --test_iterations 2000 5000 20000 30000  --eval
# python train.py -s ../mount1/marigold/pcc_pot7 -m output/pcc_pot7 --test_iterations 2000 5000 20000 30000  --eval

#python train.py -s ../mount1/marigold/blender_new/bathroom_100 -m output/bathroom_100_wopcc --eval
#python train.py -s ../mount1/marigold/blender_new/bunny_silver100 -m output/bunny_silver100_wopcc --eval 
#python train.py -s ../mount1/marigold/blender_new/vetoben_silver_100 -m output/vetoben_silver_100_wopcc --eval 
#python train.py -s ../mount1/marigold/blender_new/gold_duck2 -m output/gold_duck2 --eval 
#python train.py -s ../mount1/marigold/blender_new/livingroom -m output/livingroom --eval 

python train.py -s ../mount1/marigold/blender_new/unmetal -m output/unmetal --eval --test_iterations 2000 5000 20000 30000
python render_uncertainty2.py -m output/unmetal
python train.py -s ../mount1/marigold/blender_new/multi_obj2 -m output/multi_obj2 --eval --test_iterations 2000 5000 20000 30000
python render_uncertainty2.py -m output/multi_obj2

