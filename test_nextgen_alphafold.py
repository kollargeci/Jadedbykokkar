#!/usr/bin/env python3
"""
Test NextGen AlphaFold3 Implementation
Verify the cutting-edge features are working
"""

import asyncio
import time
import sys

async def test_nextgen_alphafold3():
    """Test the cutting-edge AlphaFold3 implementation"""
    
    print("🧬 Testing NextGen AlphaFold3 State-of-the-Art Implementation")
    print("=" * 70)
    
    try:
        from alphafold3_service import predict_protein_structure
        print("✅ NextGen AlphaFold3 service imported successfully")
        
        # Test sequences of varying complexity
        test_sequences = [
            ("Small peptide", "MKFHILLKA"),
            ("Medium protein", "MKFHILLKAQAQQLYQHVQEDEEEEEAEEQVQQLQQQQQQQPPPPPPQQQVQV"),
            ("Larger protein", "MKFHILLKAQAQQLYQHVQEDEEEEEAEEQVQQLQQQQQQQPPPPPPQQQVQVMKFHILLKAQAQQLYQHVQEDEEEEEAEEQVQQLQQQQQQQPPPPPPQQQVQV")
        ]
        
        for test_name, sequence in test_sequences:
            print(f"\n🔬 Testing {test_name} (length: {len(sequence)})")
            print(f"Sequence: {sequence[:50]}{'...' if len(sequence) > 50 else ''}")
            
            start_time = time.time()
            
            # Run prediction
            result = await predict_protein_structure(sequence, f"test_{test_name.replace(' ', '_')}")
            
            processing_time = time.time() - start_time
            
            if result.get('success'):
                print(f"✅ Prediction successful!")
                print(f"   Processing time: {result['processing_time']:.2f}s")
                print(f"   Average confidence: {result['average_confidence']:.3f}")
                print(f"   Device: {result['device']}")
                print(f"   Prediction cycles: {result['num_cycles']}")
                
                # Check advanced features
                if 'model_info' in result:
                    print(f"   Model parameters: {result['model_info'].get('parameters', 0):,}")
                    
                if 'analysis' in result:
                    analysis = result['analysis']
                    print(f"   Structural quality: {analysis.get('structural_quality', 'N/A')}")
                    
                    if 'domain_analysis' in analysis:
                        print(f"   Detected domains: {analysis['domain_analysis'].get('num_domains', 0)}")
                        
                    if 'secondary_structure' in analysis:
                        ss = analysis['secondary_structure']
                        print(f"   Secondary structure: α-helix {ss.get('alpha_helix_percentage', 0):.1f}%, β-sheet {ss.get('beta_sheet_percentage', 0):.1f}%")
                
                if 'uncertainty' in result:
                    print(f"   🎲 Uncertainty quantification: Available")
                    
            else:
                print(f"❌ Prediction failed: {result.get('error', 'Unknown error')}")
                
    except ImportError as e:
        print(f"❌ Could not import NextGen AlphaFold3: {e}")
        print("   Checking if PyTorch is available...")
        
        try:
            import torch
            print(f"✅ PyTorch available: {torch.__version__}")
            print(f"   CUDA available: {torch.cuda.is_available()}")
            print(f"   Device count: {torch.cuda.device_count()}")
        except ImportError:
            print("❌ PyTorch not available")
            
    except Exception as e:
        print(f"❌ Test error: {e}")
        
    print("\n" + "=" * 70)
    print("🎯 NextGen AlphaFold3 Test Complete")

if __name__ == "__main__":
    asyncio.run(test_nextgen_alphafold3())